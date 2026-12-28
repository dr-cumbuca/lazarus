//! Snapshots and recordings.

use crate::shm::{GRID_H, GRID_W, Output};
use crate::source::ffmpeg_command;
use anyhow::{Context, Result};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;

pub fn default_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("lazarus_output")
}

pub fn timestamp() -> String {
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        format!(
            "{:04}{:02}{:02}_{:02}{:02}{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    }
}

pub fn write_png(path: &Path, w: u32, h: u32, rgb: &[u8]) -> Result<()> {
    let f =
        std::fs::File::create(path).with_context(|| format!("cannot write {}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header()?;
    wr.write_image_data(rgb)?;
    wr.finish()?;
    Ok(())
}

pub fn rgba_to_rgb(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for p in rgba.chunks_exact(4) {
        out.extend_from_slice(&p[..3]);
    }
    out
}

pub fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let mut out = vec![255u8; rgb.len() / 3 * 4];
    for (d, s) in out.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
        d[..3].copy_from_slice(s);
    }
    out
}

/// Input and output on the working grid side by side, doubled vertically (RGBA).
pub fn side_by_side(o: &Output) -> (u32, u32, Vec<u8>) {
    let row = GRID_W * 4;
    let mut out = Vec::with_capacity(row * 4 * GRID_H);
    for y in 0..GRID_H {
        for _ in 0..2 {
            out.extend_from_slice(&o.input[y * row..(y + 1) * row]);
            out.extend_from_slice(&o.native[y * row..(y + 1) * row]);
        }
    }
    ((GRID_W * 2) as u32, (GRID_H * 2) as u32, out)
}

pub fn snapshot(
    dir: &Path,
    o: &Output,
    raw: Option<&crate::source::Raw>,
    info: serde_json::Value,
) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_millis())
        .unwrap_or(0);
    let base = format!("snapshot_{}_{ms:03}", timestamp());
    let p = |s: &str| dir.join(format!("{base}_{s}.png"));
    let (w, h, px) = crate::scale::materialize(o);
    let main = p("output");
    write_png(&main, w, h, &rgba_to_rgb(&px))?;
    write_png(
        &p("input"),
        GRID_W as u32,
        GRID_H as u32,
        &rgba_to_rgb(&o.input),
    )?;
    if o.output != 0 {
        write_png(
            &p("native"),
            GRID_W as u32,
            GRID_H as u32,
            &rgba_to_rgb(&o.native),
        )?;
    }
    let (sw, sh, sbs) = side_by_side(o);
    write_png(&p("side_by_side"), sw, sh, &rgba_to_rgb(&sbs))?;
    if let Some(r) = raw {
        write_png(&p("capture"), r.width, r.height, &r.rgb)?;
    }
    std::fs::write(
        dir.join(format!("{base}.json")),
        serde_json::to_string_pretty(&info)?,
    )?;
    Ok(main)
}

pub struct Recorder {
    pub path: PathBuf,
    tx: Option<SyncSender<Arc<Output>>>,
    thread: Option<JoinHandle<Result<u64>>>,
    pub lost: u64,
}

impl Recorder {
    pub fn start(path: PathBuf, fps: f64, side: bool) -> Result<Recorder> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let (tx, rx) = sync_channel::<Arc<Output>>(30);
        let out = path.clone();
        let thread =
            std::thread::Builder::new()
                .name("recorder".into())
                .spawn(move || -> Result<u64> {
                    let mut child: Option<std::process::Child> = None;
                    let mut size = (0, 0);
                    let mut n = 0;
                    for o in rx {
                        let (w, h, px) = if side {
                            side_by_side(&o)
                        } else {
                            crate::scale::materialize(&o)
                        };
                        if child.is_none() {
                            size = (w, h);
                            child = Some(
                                ffmpeg_command()
                                    .args([
                                        "-v",
                                        "error",
                                        "-y",
                                        "-f",
                                        "rawvideo",
                                        "-pix_fmt",
                                        "rgba",
                                        "-s",
                                        &format!("{w}x{h}"),
                                        "-r",
                                        &format!("{:.3}", fps.clamp(1.0, 240.0)),
                                        "-i",
                                        "-",
                                        "-c:v",
                                        "libx264",
                                        "-preset",
                                        "veryfast",
                                        "-crf",
                                        "14",
                                        "-pix_fmt",
                                        "yuv420p",
                                    ])
                                    .arg(&out)
                                    .stdin(Stdio::piped())
                                    .stdout(Stdio::null())
                                    .stderr(Stdio::null())
                                    .spawn()
                                    .context("ffmpeg is required for recording")?,
                            );
                        }
                        if (w, h) != size {
                            continue;
                        }
                        child
                            .as_mut()
                            .unwrap()
                            .stdin
                            .as_mut()
                            .unwrap()
                            .write_all(&px)?;
                        n += 1;
                    }
                    if let Some(mut c) = child {
                        drop(c.stdin.take());
                        let st = c.wait()?;
                        anyhow::ensure!(st.success(), "ffmpeg failed while recording");
                    }
                    Ok(n)
                })?;
        Ok(Recorder {
            path,
            tx: Some(tx),
            thread: Some(thread),
            lost: 0,
        })
    }

    pub fn put(&mut self, o: Arc<Output>) {
        if let Some(tx) = &self.tx {
            if let Err(TrySendError::Full(_)) = tx.try_send(o) {
                self.lost += 1;
            }
        }
    }

    pub fn finish(mut self) -> Result<u64> {
        self.tx = None;
        self.thread
            .take()
            .unwrap()
            .join()
            .map_err(|_| anyhow::anyhow!("recorder thread failed"))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Output {
        let px = Arc::new(vec![128u8; GRID_W * GRID_H * 4]);
        Output {
            seq: 1,
            frame_id: 0,
            t_cap: 0,
            t_done: 0,
            generation: 0,
            redecoded: false,
            output: 1,
            aspect: 0,
            filter: 1,
            timing: [0.0; 4],
            input: px.clone(),
            native: px,
        }
    }

    #[test]
    fn snapshot_and_recording() {
        let dir = std::env::temp_dir().join(format!("lazarus-live-test-{}", std::process::id()));
        let f = Arc::new(frame());
        let p = snapshot(&dir, &f, None, serde_json::json!({})).unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&p).unwrap()))
            .read_info()
            .unwrap();
        assert_eq!((dec.info().width, dec.info().height), (1280, 720));
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok()
        {
            let mut r = Recorder::start(dir.join("rec.mp4"), 30.0, false).unwrap();
            for _ in 0..5 {
                r.put(f.clone());
            }
            assert_eq!(r.finish().unwrap(), 5);
            assert!(std::fs::metadata(dir.join("rec.mp4")).unwrap().len() > 0);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
