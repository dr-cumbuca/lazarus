//! Inference worker: the in-process Rust engine or the fallback Python process, and the control channel.

use crate::shm::{Output, Shm};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub const OUTPUTS: [&str; 5] = ["native", "720p", "1080p", "1440p", "2160p"];
pub const ASPECTS: [&str; 2] = ["4:3", "8:7"];
pub const FILTERS: [&str; 2] = ["nearest", "sharp-bilinear"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub pipeline: String,
    pub scene_mode: String,
    pub window: u32,
    pub grid: String,
    pub post_filter: bool,
    /// Aligned logit sum across frames. Off by default: it ghosts moving sprites in live play.
    pub temporal: bool,
    pub weights: Option<String>,
    pub device: Option<String>,
    pub output: String,
    pub aspect: String,
    pub filter: String,
    pub region: Option<[f32; 4]>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            pipeline: "plain".into(),
            scene_mode: "scene".into(),
            window: 3,
            grid: "round".into(),
            post_filter: false,
            temporal: false,
            weights: None,
            device: None,
            output: "native".into(),
            aspect: "4:3".into(),
            filter: "sharp-bilinear".into(),
            region: None,
        }
    }
}

pub fn find_repo(explicit: Option<&Path>) -> Result<PathBuf> {
    let ok = |p: &Path| p.join("lazarus").join("live_worker.py").is_file();
    if let Some(p) = explicit
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("LAZARUS_REPO").map(PathBuf::from))
    {
        if ok(&p) {
            return Ok(p.canonicalize()?);
        }
        bail!("{} does not contain lazarus/live_worker.py", p.display());
    }
    let starts = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            if ok(dir) {
                return Ok(dir.to_path_buf());
            }
        }
    }
    bail!("Lazarus repository not found; pass --repo or set LAZARUS_REPO")
}

pub fn find_python(explicit: Option<&str>) -> String {
    explicit
        .map(str::to_owned)
        .or_else(|| std::env::var("LAZARUS_PYTHON").ok())
        .unwrap_or_else(|| "python3".into())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    Rust,
    Python,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            EngineKind::Rust => "Rust (ONNX Runtime)",
            EngineKind::Python => "Python (PyTorch)",
        }
    }
}

enum Backend {
    Python {
        child: Child,
        stdin: Option<ChildStdin>,
    },
    Native {
        tx: Sender<Value>,
        thread: Option<JoinHandle<()>>,
    },
}

pub struct Worker {
    pub shm: Arc<Shm>,
    pub kind: EngineKind,
    backend: Backend,
    pub events: Receiver<Value>,
    latest: Arc<Mutex<Option<Arc<Output>>>>,
    pub tap: Arc<Mutex<Option<Box<dyn FnMut(&Arc<Output>) + Send>>>>,
    stop: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn start(
        kind: EngineKind,
        repo: &Path,
        python: &str,
        shm: Arc<Shm>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        let (tx, events) = channel();
        let backend = match kind {
            EngineKind::Rust => {
                let (ctx, crx) = channel();
                let (s, w, r, p) = (
                    shm.clone(),
                    wake.clone(),
                    repo.to_path_buf(),
                    python.to_string(),
                );
                let thread =
                    std::thread::Builder::new()
                        .name("inference".into())
                        .spawn(move || {
                            native_loop(&s, &r, &p, crx, |v| {
                                let _ = tx.send(v);
                                w();
                            });
                        })?;
                Backend::Native {
                    tx: ctx,
                    thread: Some(thread),
                }
            }
            EngineKind::Python => {
                let mut cmd = Command::new(python);
                cmd.args(["-u", "-m", "lazarus.live_worker", "--shm"])
                    .arg(&shm.path)
                    .current_dir(repo)
                    .env("PYTHONPATH", repo)
                    .env("PYTHONDONTWRITEBYTECODE", "1")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit());
                unsafe {
                    cmd.pre_exec(|| {
                        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                        Ok(())
                    });
                }
                let mut child = cmd
                    .spawn()
                    .with_context(|| format!("cannot start {python}"))?;
                let stdin = child.stdin.take();
                let stdout = child.stdout.take().unwrap();
                let w = wake.clone();
                std::thread::spawn(move || {
                    for line in BufReader::new(stdout).lines() {
                        let Ok(line) = line else { break };
                        if let Ok(v) = serde_json::from_str::<Value>(&line) {
                            if tx.send(v).is_err() {
                                return;
                            }
                            w();
                        }
                    }
                    let _ = tx.send(json!({"event": "exited"}));
                    w();
                });
                Backend::Python { child, stdin }
            }
        };
        let latest = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let tap: Arc<Mutex<Option<Box<dyn FnMut(&Arc<Output>) + Send>>>> = Default::default();
        let (s, l, st, tp) = (shm.clone(), latest.clone(), stop.clone(), tap.clone());
        let first = s.output_seq();
        let reader = std::thread::spawn(move || {
            let mut last = first;
            while !st.load(Ordering::Relaxed) {
                if let Some(o) = s.take_output(last) {
                    last = o.seq;
                    let o = Arc::new(o);
                    if let Some(f) = tp.lock().unwrap().as_mut() {
                        f(&o);
                    }
                    *l.lock().unwrap() = Some(o);
                    wake();
                } else {
                    std::thread::sleep(Duration::from_micros(300));
                }
            }
        });
        Ok(Worker {
            shm,
            kind,
            backend,
            events,
            latest,
            tap,
            stop,
            reader: Some(reader),
        })
    }

    pub fn send(&mut self, msg: Value) {
        match &mut self.backend {
            Backend::Native { tx, .. } => {
                let _ = tx.send(msg);
            }
            Backend::Python { stdin, .. } => {
                if let Some(s) = stdin.as_mut() {
                    let line = format!("{msg}\n");
                    if s.write_all(line.as_bytes())
                        .and_then(|_| s.flush())
                        .is_err()
                    {
                        *stdin = None;
                    }
                }
            }
        }
    }

    pub fn configure(&mut self, s: &Settings) {
        self.send(json!({"cmd": "settings", "settings": s}));
    }

    pub fn take(&self) -> Option<Arc<Output>> {
        self.latest.lock().unwrap().take()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Worker {
    /// Stops the engine; the ring stays usable by another worker.
    pub fn shutdown(&mut self) {
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        self.send(json!({"cmd": "quit"}));
        self.stop.store(true, Ordering::Relaxed);
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
        match &mut self.backend {
            Backend::Native { thread, .. } => {
                if let Some(t) = thread.take() {
                    let _ = t.join();
                }
            }
            Backend::Python { child, stdin } => {
                *stdin = None;
                let mut done = false;
                for _ in 0..40 {
                    if let Ok(Some(_)) = child.try_wait() {
                        done = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                if !done {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
        self.shm.set_busy(false);
    }
}

fn scaling(s: &Settings) -> [usize; 3] {
    let idx = |list: &[&str], v: &str| list.iter().position(|x| *x == v).unwrap_or(0);
    [
        idx(&OUTPUTS, &s.output),
        idx(&ASPECTS, &s.aspect),
        idx(&FILTERS, &s.filter),
    ]
}

fn native_loop(shm: &Shm, repo: &Path, python: &str, rx: Receiver<Value>, emit: impl Fn(Value)) {
    use crate::engine::{Engine, cuda_devices};
    use crate::shm::InputMeta;
    let mut devices = cuda_devices();
    devices.push(("cpu".into(), "CPU".into()));
    let devices: Vec<Value> = devices
        .into_iter()
        .map(|(id, label)| json!({"id": id, "label": label}))
        .collect();
    let ready = |e: &Engine| {
        json!({"event": "ready", "weights": e.settings.weights, "device": e.settings.device, "precision": "FP32",
               "devices": devices, "settings": e.settings})
    };
    let mut engine: Option<Engine> = None;
    let mut last_in = 0u64;
    let mut meta: Option<InputMeta> = None;
    let mut generation: Option<u32> = None;
    let mut paused = false;
    loop {
        loop {
            let msg = match rx.try_recv() {
                Ok(m) => m,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(_) => return,
            };
            match msg["cmd"].as_str().unwrap_or("") {
                "quit" => return,
                "settings" => {
                    let s: Settings = match serde_json::from_value(msg["settings"].clone()) {
                        Ok(s) => s,
                        Err(e) => {
                            emit(json!({"event": "error", "text": e.to_string()}));
                            continue;
                        }
                    };
                    match engine.as_mut() {
                        None => {
                            emit(json!({"event": "status", "text": "Loading model..."}));
                            match Engine::new(repo, python, &s) {
                                Ok(e) => {
                                    emit(ready(&e));
                                    engine = Some(e);
                                }
                                Err(e) => emit(json!({"event": "error", "text": format!("{e:#}")})),
                            }
                        }
                        Some(e) => match e.configure(&s) {
                            Ok(true) => {
                                meta = None;
                                emit(ready(e));
                            }
                            Ok(false) => {
                                emit(json!({"event": "configured", "settings": e.settings}));
                                if let Some(m) = meta
                                    && (paused || shm.input_seq() <= last_in)
                                {
                                    let t = std::time::Instant::now();
                                    match e.decode() {
                                        Ok(out) => {
                                            let ms = t.elapsed().as_secs_f32() * 1000.0;
                                            shm.publish(
                                                &m,
                                                e.last_input().unwrap(),
                                                &out,
                                                [0.0, 0.0, ms, 0.0],
                                                scaling(&e.settings),
                                                true,
                                            );
                                        }
                                        Err(err) => emit(
                                            json!({"event": "error", "text": format!("{err:#}")}),
                                        ),
                                    }
                                }
                            }
                            Err(err) => {
                                emit(json!({"event": "settings", "settings": e.settings}));
                                emit(json!({"event": "error", "text": format!("{err:#}")}));
                            }
                        },
                    }
                }
                "reset" => {
                    if let Some(e) = engine.as_mut() {
                        e.reset();
                    }
                    meta = None;
                }
                "pause" => paused = msg["on"].as_bool().unwrap_or(false),
                other => {
                    emit(json!({"event": "error", "text": format!("unknown command {other}")}))
                }
            }
        }
        let item = if engine.is_some() && !paused {
            shm.take_input(last_in)
        } else {
            None
        };
        let Some(f) = item else {
            std::thread::sleep(Duration::from_micros(300));
            continue;
        };
        let e = engine.as_mut().unwrap();
        last_in = f.seq;
        if generation != Some(f.generation) {
            e.reset();
            generation = Some(f.generation);
        }
        let m = InputMeta {
            frame_id: f.frame_id,
            t_cap: f.t_cap,
            generation: f.generation,
        };
        match e.push(f.rgb, f.pre_ms) {
            Ok((out, timing)) => {
                meta = Some(m);
                shm.publish(
                    &m,
                    e.last_input().unwrap(),
                    &out,
                    timing,
                    scaling(&e.settings),
                    false,
                );
                shm.set_busy(false);
            }
            Err(err) => {
                shm.set_busy(false);
                meta = None;
                e.reset();
                emit(json!({"event": "error", "text": format!("Inference failed: {err:#}")}));
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
}
