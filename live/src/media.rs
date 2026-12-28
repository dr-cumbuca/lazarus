//! Sequential playback of a video file or a folder of frames.

use crate::shm::{GRID_H, GRID_W, IN_BYTES, Shm, now_ns};
use crate::source::{Raw, ffmpeg_command};
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const VIDEO_EXT: [&str; 6] = ["mp4", "avi", "mkv", "mov", "webm", "m4v"];
const IMAGE_EXT: [&str; 6] = ["png", "bmp", "jpg", "jpeg", "tif", "tiff"];

pub struct Control {
    pub playing: bool,
    pub speed: f64,
    pub looping: bool,
    pub seek: Option<u64>,
    pub force: bool,
    pub index: u64,
    pub ended: bool,
    pub error: Option<String>,
    /// Latest decoded frame, kept for the Original view.
    pub raw: Option<Arc<Raw>>,
    /// False while the Original view is shown: frames are decoded for display but not fed to inference.
    pub feed: bool,
    /// Set when feeding resumes, so the next frame resets the engine state like a seek does.
    pub resume: bool,
    raw_id: u64,
}

pub struct Media {
    pub label: String,
    pub count: u64,
    pub fps: f64,
    pub size: (u32, u32),
    pub ctl: Arc<Mutex<Control>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

fn probe(path: &Path) -> Result<(u32, u32, f64, u64)> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("ffprobe is required to open media")?;
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
    let s = &v["streams"][0];
    let (Some(w), Some(h)) = (s["width"].as_u64(), s["height"].as_u64()) else {
        bail!("cannot read {}", path.display());
    };
    let mut r = s["r_frame_rate"].as_str().unwrap_or("0/1").split('/');
    let n: f64 = r.next().unwrap_or("0").parse().unwrap_or(0.0);
    let d: f64 = r.next().unwrap_or("1").parse().unwrap_or(1.0);
    let fps = if n > 0.0 && d > 0.0 { n / d } else { 60.0 };
    let num = |x: &serde_json::Value| x.as_str().and_then(|s| s.parse::<f64>().ok());
    let count = num(&s["nb_frames"])
        .or_else(|| num(&v["format"]["duration"]).map(|d| (d * fps).round()))
        .unwrap_or(0.0);
    Ok((w as u32, h as u32, fps, count as u64))
}

struct Decoder {
    path: PathBuf,
    files: Vec<PathBuf>,
    filter: String,
    fps: f64,
    proc: Option<Child>,
    pos: u64,
}

impl Decoder {
    fn close(&mut self) {
        if let Some(mut c) = self.proc.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn spawn(&self, input: &Path, start: u64) -> Result<Child> {
        let mut c = ffmpeg_command();
        c.args(["-v", "error", "-nostdin"]);
        if start > 0 {
            c.args(["-ss", &format!("{:.6}", (start as f64 - 0.25) / self.fps)]);
        }
        c.arg("-i")
            .arg(input)
            .args([
                "-vf",
                &self.filter,
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        c.spawn().context("ffmpeg is required to open media")
    }

    fn seek(&mut self, i: u64) {
        self.close();
        self.pos = i;
    }

    fn read(&mut self) -> Result<Option<Vec<u8>>> {
        let mut buf = vec![0u8; IN_BYTES];
        if !self.files.is_empty() {
            let Some(f) = self.files.get(self.pos as usize).cloned() else {
                return Ok(None);
            };
            let mut c = self.spawn(&f, 0)?;
            let r = c.stdout.as_mut().unwrap().read_exact(&mut buf);
            let _ = c.kill();
            let _ = c.wait();
            r.with_context(|| format!("cannot read image {}", f.display()))?;
            self.pos += 1;
            return Ok(Some(buf));
        }
        if self.proc.is_none() {
            self.proc = Some(self.spawn(&self.path, self.pos)?);
        }
        if self
            .proc
            .as_mut()
            .unwrap()
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut buf)
            .is_err()
        {
            self.close();
            return Ok(None);
        }
        self.pos += 1;
        Ok(Some(buf))
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.close();
    }
}

/// Generation used for a media stream. The low bits change on every seek so the worker resets its state.
pub fn media_generation(base: u32, epoch: u32) -> u32 {
    (base << 12) | (epoch & 0xfff)
}

impl Media {
    pub fn open(
        path: &Path,
        resample: bool,
        shm: Arc<Shm>,
        generation: u32,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Media> {
        if !path.exists() {
            bail!("not found: {}", path.display());
        }
        let mut files = Vec::new();
        let (w, h, fps, count);
        if path.is_dir() {
            files = std::fs::read_dir(path)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension().is_some_and(|e| {
                        IMAGE_EXT.contains(&e.to_string_lossy().to_lowercase().as_str())
                    })
                })
                .collect();
            files.sort();
            if files.is_empty() {
                bail!("no images found in {}", path.display());
            }
            let p = probe(&files[0])?;
            (w, h, fps, count) = (p.0, p.1, 60.0, files.len() as u64);
        } else {
            (w, h, fps, count) = probe(path)?;
        }
        let filter = if (w, h) == (GRID_W as u32, GRID_H as u32) {
            "format=rgb24".to_string()
        } else if (w, h) == (GRID_W as u32 / 2, GRID_H as u32) {
            "format=rgb24,scale=512:240:flags=neighbor".to_string()
        } else if resample {
            "format=rgb24,scale=512:240:flags=area".to_string()
        } else {
            bail!("frame size {w}x{h} is not 512x240 (enable resampling in Settings > Image)");
        };
        let ctl = Arc::new(Mutex::new(Control {
            playing: false,
            speed: 1.0,
            looping: false,
            seek: Some(0),
            force: false,
            index: 0,
            ended: false,
            error: None,
            raw: None,
            feed: true,
            resume: false,
            raw_id: 0,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let (c, st) = (ctl.clone(), stop.clone());
        let path_buf = path.to_path_buf();
        let thread = std::thread::Builder::new()
            .name("media".into())
            .spawn(move || {
                let mut dec = Decoder {
                    path: path_buf,
                    files,
                    filter,
                    fps,
                    proc: None,
                    pos: 0,
                };
                let mut epoch = 0u32;
                let mut deadline = Instant::now();
                while !st.load(Ordering::Relaxed) {
                    if !shm.worker_idle() {
                        std::thread::sleep(Duration::from_micros(300));
                        continue;
                    }
                    let (seek, playing, speed, looping, force) = {
                        let mut g = c.lock().unwrap();
                        (
                            g.seek.take(),
                            g.playing,
                            g.speed,
                            g.looping,
                            std::mem::take(&mut g.force),
                        )
                    };
                    if let Some(i) = seek {
                        if i != dec.pos || epoch == 0 || force {
                            dec.seek(i);
                            epoch += 1;
                        }
                    } else if !playing {
                        deadline = Instant::now();
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    } else {
                        let now = Instant::now();
                        if deadline > now {
                            std::thread::sleep((deadline - now).min(Duration::from_millis(5)));
                            continue;
                        }
                        let step = Duration::from_secs_f64(1.0 / (fps * speed.max(0.05)));
                        deadline = (deadline + step)
                            .max(now.checked_sub(Duration::from_millis(100)).unwrap_or(now));
                    }
                    let t0 = Instant::now();
                    let t_cap = now_ns();
                    let mut frame = dec.read();
                    if matches!(frame, Ok(None)) && seek.is_none() && looping && dec.pos > 0 {
                        dec.seek(0);
                        epoch += 1;
                        frame = dec.read();
                    }
                    match frame {
                        Ok(Some(f)) => {
                            let idx = dec.pos - 1;
                            let feed = {
                                let mut g = c.lock().unwrap();
                                g.raw_id += 1;
                                g.raw = Some(Arc::new(Raw {
                                    width: GRID_W as u32,
                                    height: GRID_H as u32,
                                    rgb: f.clone(),
                                    id: g.raw_id,
                                }));
                                if g.feed && std::mem::take(&mut g.resume) {
                                    epoch += 1;
                                }
                                g.index = idx;
                                g.ended = false;
                                g.feed
                            };
                            if !feed {
                                wake();
                                continue;
                            }
                            shm.push_input(
                                &f,
                                idx,
                                t_cap,
                                media_generation(generation, epoch),
                                t0.elapsed().as_secs_f32() * 1000.0,
                            );
                        }
                        Ok(None) => {
                            let mut g = c.lock().unwrap();
                            g.playing = false;
                            g.ended = true;
                            wake();
                        }
                        Err(e) => {
                            let mut g = c.lock().unwrap();
                            g.playing = false;
                            g.error = Some(e.to_string());
                            wake();
                        }
                    }
                }
            })?;
        let label = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        Ok(Media {
            label,
            count,
            fps,
            size: (w, h),
            ctl,
            stop,
            thread: Some(thread),
        })
    }

    pub fn play(&self, on: bool) {
        let mut g = self.ctl.lock().unwrap();
        if on && (g.ended || (self.count > 0 && g.index + 1 >= self.count)) {
            g.seek = Some(0);
        }
        g.playing = on;
    }

    pub fn seek(&self, i: u64) {
        let i = if self.count > 0 {
            i.min(self.count - 1)
        } else {
            i
        };
        self.ctl.lock().unwrap().seek = Some(i);
    }

    /// Starts or stops feeding decoded frames to the inference engine. When feeding resumes while
    /// playback is paused, the current frame is decoded again so the processed view catches up.
    pub fn set_feed(&self, on: bool) {
        let mut g = self.ctl.lock().unwrap();
        if g.feed == on {
            return;
        }
        g.feed = on;
        if on {
            g.resume = true;
            if !g.playing {
                g.seek = Some(g.index);
                g.force = true;
            }
        }
    }

    pub fn raw(&self) -> Option<Arc<Raw>> {
        self.ctl.lock().unwrap().raw.clone()
    }

    pub fn playing(&self) -> bool {
        self.ctl.lock().unwrap().playing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_and_seek() {
        let dir = std::env::temp_dir().join(format!("lazarus-media-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.mkv");
        let ok = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=512x240:rate=30",
                "-t",
                "2",
                "-c:v",
                "ffv1",
            ])
            .arg(&path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            return;
        }
        let shm = Arc::new(Shm::create().unwrap());
        let m = Media::open(&path, true, shm.clone(), 1, Arc::new(|| {})).unwrap();
        assert_eq!(m.count, 60);
        let wait = |want: u64| {
            let end = Instant::now() + Duration::from_secs(5);
            while Instant::now() < end {
                if let Some(id) = shm.consume_input_for_test() {
                    if id == want {
                        return true;
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            false
        };
        assert!(wait(0));
        m.seek(40);
        assert!(wait(40));
        m.seek(41);
        assert!(wait(41));
        m.seek(10);
        assert!(wait(10));
        drop(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

impl Drop for Media {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
