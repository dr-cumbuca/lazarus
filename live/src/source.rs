//! Capture sources and the capture thread that feeds the worker.

use crate::crop::{Crop, Resampler, default_crop};
use crate::shm::{IN_BYTES, Shm, now_ns};
use crate::v4l2::{self, Mode};
use anyhow::{Context, Result, bail};
use std::collections::VecDeque;
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub struct Raw {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub id: u64,
}

#[derive(Clone, Debug)]
pub enum SourceSpec {
    Device {
        path: String,
        mode: Mode,
    },
    File {
        path: String,
        simulate: Option<(u32, u32)>,
        pace: bool,
    },
}

pub fn ffmpeg_command() -> Command {
    let mut c = Command::new("ffmpeg");
    unsafe {
        c.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    c
}

struct FileSource {
    path: String,
    filter: String,
    width: u32,
    height: u32,
    fps: f64,
    pace: bool,
    proc: Option<Child>,
    next: Option<Instant>,
}

impl FileSource {
    fn open(path: &str, simulate: Option<(u32, u32)>, pace: bool) -> Result<Self> {
        if !Path::new(path).is_file() {
            bail!("file not found: {path}");
        }
        let out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate",
                "-of",
                "csv=p=0",
                path,
            ])
            .output()
            .context("ffprobe is required for simulated capture")?;
        let text = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = text.lines().next().unwrap_or("").split(',').collect();
        if parts.len() < 3 {
            bail!("cannot read video stream from {path}");
        }
        let (w, h): (u32, u32) = (parts[0].trim().parse()?, parts[1].trim().parse()?);
        let mut r = parts[2].trim().split('/');
        let n: f64 = r.next().unwrap_or("0").parse().unwrap_or(0.0);
        let d: f64 = r.next().unwrap_or("1").parse().unwrap_or(1.0);
        let fps = if n > 0.0 && d > 0.0 { n / d } else { 60.0 };
        let (width, height) = simulate.unwrap_or((w, h));
        let (wh, fl) = if simulate.is_some() {
            (format!("{width}:{height}:"), "bilinear+")
        } else {
            (String::new(), "")
        };
        let filter = format!(
            "scale={wh}in_color_matrix=bt709:in_range=tv:out_range=pc:flags={fl}accurate_rnd+full_chroma_int,format=rgb24"
        );
        Ok(FileSource {
            path: path.into(),
            filter,
            width,
            height,
            fps,
            pace,
            proc: None,
            next: None,
        })
    }

    fn read(&mut self) -> Result<Vec<u8>> {
        let n = self.width as usize * self.height as usize * 3;
        for _ in 0..2 {
            if self.proc.is_none() {
                let child = ffmpeg_command()
                    .args([
                        "-v",
                        "error",
                        "-nostdin",
                        "-i",
                        &self.path,
                        "-vf",
                        &self.filter,
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .context("ffmpeg is required for simulated capture")?;
                self.proc = Some(child);
            }
            let mut buf = vec![0u8; n];
            if self
                .proc
                .as_mut()
                .unwrap()
                .stdout
                .as_mut()
                .unwrap()
                .read_exact(&mut buf)
                .is_ok()
            {
                if self.pace {
                    let now = Instant::now();
                    let step = Duration::from_secs_f64(1.0 / self.fps);
                    let next = match self.next {
                        Some(t)
                            if now.saturating_duration_since(t) <= Duration::from_millis(100) =>
                        {
                            t + step
                        }
                        _ => now,
                    };
                    self.next = Some(next);
                    if next > now {
                        std::thread::sleep(next - now);
                    }
                }
                return Ok(buf);
            }
            self.close();
        }
        bail!("no frames could be decoded from {}", self.path)
    }

    fn close(&mut self) {
        if let Some(mut c) = self.proc.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for FileSource {
    fn drop(&mut self) {
        self.close();
    }
}

enum Source {
    Device(v4l2::Capture),
    File(FileSource),
}

#[derive(Default)]
pub struct Rate {
    times: VecDeque<u64>,
}

impl Rate {
    pub fn tick(&mut self, t: u64) {
        self.times.push_back(t);
        while self.times.len() > 2 && t.saturating_sub(self.times[0]) > 2_000_000_000 {
            self.times.pop_front();
        }
    }
    pub fn fps(&self) -> f64 {
        let (Some(&a), Some(&b)) = (self.times.front(), self.times.back()) else {
            return 0.0;
        };
        if self.times.len() < 3 || b <= a || now_ns().saturating_sub(b) > 2_000_000_000 {
            return 0.0;
        }
        (self.times.len() - 1) as f64 * 1e9 / (b - a) as f64
    }
}

pub struct Shared {
    pub crop: Mutex<Crop>,
    pub raw: Mutex<Option<Arc<Raw>>>,
    pub history: Mutex<VecDeque<Arc<Raw>>>,
    pub rate: Mutex<Rate>,
    pub error: Mutex<Option<String>>,
    pub keep_raw: AtomicBool,
    pub paused: AtomicBool,
    /// False while the Original view is shown: frames are kept for display but not fed to inference.
    pub feed: AtomicBool,
    /// Incremented when feeding resumes, so the engine resets its temporal state like a scene cut.
    pub epoch: AtomicU32,
}

pub struct Stream {
    pub shared: Arc<Shared>,
    pub label: String,
    pub mode: Mode,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Stream {
    pub fn start(
        spec: &SourceSpec,
        crop: Option<Crop>,
        shm: Arc<Shm>,
        generation: u32,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Stream> {
        let (mut source, label, mode) = match spec {
            SourceSpec::Device { path, mode } => {
                let c = v4l2::Capture::open(path, mode)?;
                let m = c.mode.clone();
                (Source::Device(c), path.clone(), m)
            }
            SourceSpec::File {
                path,
                simulate,
                pace,
            } => {
                let f = FileSource::open(path, *simulate, *pace)?;
                let m = Mode::new("file", f.width, f.height, f.fps);
                let name = Path::new(path)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                (Source::File(f), name, m)
            }
        };
        let (w, h) = (mode.width, mode.height);
        let shared = Arc::new(Shared {
            crop: Mutex::new(crop.unwrap_or_else(|| default_crop(w, h))),
            raw: Mutex::new(None),
            history: Mutex::new(VecDeque::new()),
            rate: Mutex::new(Rate::default()),
            error: Mutex::new(None),
            keep_raw: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            feed: AtomicBool::new(true),
            epoch: AtomicU32::new(0),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let (sh, st) = (shared.clone(), stop.clone());
        let pending: Arc<(Mutex<Option<(Arc<Raw>, u64)>>, std::sync::Condvar)> = Default::default();
        let (pend, fsh, fst) = (pending.clone(), shared.clone(), stop.clone());
        let feeder = std::thread::Builder::new()
            .name("feeder".into())
            .spawn(move || {
                let mut resampler = Resampler::default();
                let mut grid = vec![0u8; IN_BYTES];
                while !fst.load(Ordering::Relaxed) {
                    // Wait until the worker has taken the previous frame, then crop the newest capture.
                    if !shm.worker_idle() {
                        std::thread::sleep(Duration::from_micros(300));
                        continue;
                    }
                    let item = {
                        let mut g = pend.0.lock().unwrap();
                        if g.is_none() {
                            g = pend.1.wait_timeout(g, Duration::from_millis(20)).unwrap().0;
                        }
                        g.take()
                    };
                    let Some((raw, t_cap)) = item else { continue };
                    if !fsh.feed.load(Ordering::Relaxed) {
                        continue;
                    }
                    let crop = *fsh.crop.lock().unwrap();
                    let t0 = Instant::now();
                    resampler.apply(&raw.rgb, raw.width, raw.height, crop, &mut grid);
                    let pre = t0.elapsed().as_secs_f32() * 1000.0;
                    {
                        let mut hist = fsh.history.lock().unwrap();
                        hist.push_back(raw.clone());
                        while hist.len() > 6 {
                            hist.pop_front();
                        }
                    }
                    shm.push_input(
                        &grid,
                        raw.id,
                        t_cap,
                        crate::media::media_generation(
                            generation,
                            fsh.epoch.load(Ordering::Relaxed),
                        ),
                        pre,
                    );
                }
            })?;
        let thread = std::thread::Builder::new()
            .name("capture".into())
            .spawn(move || {
                let mut id = 0u64;
                let mut last_ok = Instant::now();
                while !st.load(Ordering::Relaxed) {
                    let frame = match &mut source {
                        Source::Device(c) => c.read(100),
                        Source::File(f) => f.read().map(Some),
                    };
                    let rgb = match frame {
                        Ok(Some(f)) => f,
                        Ok(None) => {
                            if last_ok.elapsed() > Duration::from_secs(5) {
                                *sh.error.lock().unwrap() =
                                    Some("the capture source stopped delivering frames".into());
                                wake();
                                break;
                            }
                            continue;
                        }
                        Err(e) => {
                            *sh.error.lock().unwrap() = Some(e.to_string());
                            wake();
                            break;
                        }
                    };
                    last_ok = Instant::now();
                    let t_cap = now_ns();
                    id += 1;
                    sh.rate.lock().unwrap().tick(t_cap);
                    if sh.paused.load(Ordering::Relaxed) {
                        continue;
                    }
                    let raw = Arc::new(Raw {
                        width: w,
                        height: h,
                        rgb,
                        id,
                    });
                    *sh.raw.lock().unwrap() = Some(raw.clone());
                    if sh.feed.load(Ordering::Relaxed) {
                        *pending.0.lock().unwrap() = Some((raw, t_cap));
                        pending.1.notify_one();
                    }
                    if sh.keep_raw.load(Ordering::Relaxed) {
                        wake();
                    }
                }
            })?;
        Ok(Stream {
            shared,
            label,
            mode,
            stop,
            threads: vec![thread, feeder],
        })
    }

    pub fn crop(&self) -> Crop {
        *self.shared.crop.lock().unwrap()
    }
    pub fn set_crop(&self, c: Crop) {
        *self.shared.crop.lock().unwrap() = c;
    }
    /// Starts or stops feeding captured frames to the inference engine.
    pub fn set_feed(&self, on: bool) {
        let was = self.shared.feed.swap(on, Ordering::Relaxed);
        if on && !was {
            self.shared.epoch.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn raw_for(&self, id: u64) -> Option<Arc<Raw>> {
        self.shared
            .history
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.id == id)
            .cloned()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
