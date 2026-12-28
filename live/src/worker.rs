//! Python inference worker process and the control channel.

use crate::shm::{Output, Shm};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub const OUTPUTS: [&str; 5] = ["native", "720p", "1080p", "1440p", "2160p"];
pub const ASPECTS: [&str; 2] = ["4:3", "8:7"];
pub const FILTERS: [&str; 2] = ["nearest", "sharp-bilinear"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub pipeline: String,
    pub scene_mode: String,
    pub window: u32,
    pub grid: String,
    pub post_filter: bool,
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

pub struct Worker {
    pub shm: Arc<Shm>,
    child: Child,
    stdin: Option<ChildStdin>,
    pub events: Receiver<Value>,
    latest: Arc<Mutex<Option<Arc<Output>>>>,
    pub tap: Arc<Mutex<Option<Box<dyn FnMut(&Arc<Output>) + Send>>>>,
    stop: Arc<AtomicBool>,
    reader: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn start(repo: &Path, python: &str, wake: Arc<dyn Fn() + Send + Sync>) -> Result<Self> {
        let shm = Arc::new(Shm::create()?);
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
        let (tx, events) = channel();
        let w = wake.clone();
        let s = shm.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if v["event"] == "hello" {
                        s.unlink();
                    }
                    if tx.send(v).is_err() {
                        return;
                    }
                    w();
                }
            }
            let _ = tx.send(json!({"event": "exited"}));
            w();
        });
        let latest = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let tap: Arc<Mutex<Option<Box<dyn FnMut(&Arc<Output>) + Send>>>> = Default::default();
        let (s, l, st, tp) = (shm.clone(), latest.clone(), stop.clone(), tap.clone());
        let reader = std::thread::spawn(move || {
            let mut last = 0;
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
            child,
            stdin,
            events,
            latest,
            tap,
            stop,
            reader: Some(reader),
        })
    }

    pub fn send(&mut self, msg: Value) {
        if let Some(stdin) = self.stdin.as_mut() {
            let line = format!("{msg}\n");
            if stdin
                .write_all(line.as_bytes())
                .and_then(|_| stdin.flush())
                .is_err()
            {
                self.stdin = None;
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
        self.send(json!({"cmd": "quit"}));
        self.stdin = None;
        self.stop.store(true, Ordering::Relaxed);
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
        for _ in 0..40 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
