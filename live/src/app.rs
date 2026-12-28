//! The lazarus-live window.

use crate::Args;
use crate::config::{self, Saved};
use crate::crop::{self, Crop};
use crate::layout::{self, Fit, Params, R, Scene, View};
use crate::media::{self, Media};
use crate::render::{self, Pending, Upload};
use crate::save::{self, Recorder};
use crate::shm::{GRID_H, GRID_W, Output, now_ns};
use crate::source::{Rate, Raw, SourceSpec, Stream};
use crate::theme::*;
use crate::v4l2::{self, Device, Mode};
use crate::worker::{ASPECTS, EngineKind, FILTERS, OUTPUTS, Settings, Worker};
use eframe::egui::{
    self, Align, Color32, FontId, Key, Layout, Modifiers, Pos2, Rect, RichText, Sense, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Image,
    Source,
    Tools,
}

#[derive(Default)]
struct Series(VecDeque<f32>);

impl Series {
    fn add(&mut self, v: f32) {
        self.0.push_back(v);
        if self.0.len() > 600 {
            self.0.pop_front();
        }
    }
    fn mean(&self) -> f32 {
        if self.0.is_empty() {
            0.0
        } else {
            self.0.iter().sum::<f32>() / self.0.len() as f32
        }
    }
    fn p95(&self) -> f32 {
        if self.0.is_empty() {
            return 0.0;
        }
        let mut v: Vec<f32> = self.0.iter().copied().collect();
        v.sort_by(f32::total_cmp);
        v[((v.len() - 1) as f32 * 0.95).round() as usize]
    }
}

#[derive(Default)]
struct Stats {
    inf: Series,
    pre: Series,
    post: Series,
    latency: Series,
    worker_latency: Series,
    upload: Series,
    ui: Series,
    interval: Series,
    rate: Rate,
    frames: u64,
}

enum Job {
    Notice(String, bool),
    Open(PathBuf),
    Simulate(PathBuf),
    Weights(PathBuf),
}

/// Values edited in the settings panel. They take effect only when Apply is pressed.
#[derive(Clone, PartialEq)]
struct Draft {
    settings: Settings,
    engine: EngineKind,
    fit: Fit,
    resample: bool,
    region: Option<[f32; 4]>,
    region_on: bool,
    crop: Crop,
    speed: f64,
    looping: bool,
    overlay: bool,
}

impl Draft {
    /// Follows changes made outside the panel for every value the user has not edited.
    fn follow(&mut self, base: &Draft, now: &Draft) {
        macro_rules! f {
            ($($p:ident).+) => {
                if self.$($p).+ == base.$($p).+ {
                    self.$($p).+ = now.$($p).+.clone();
                }
            };
        }
        f!(settings.pipeline);
        f!(settings.scene_mode);
        f!(settings.window);
        f!(settings.grid);
        f!(settings.post_filter);
        f!(settings.temporal);
        f!(settings.weights);
        f!(settings.device);
        f!(settings.output);
        f!(settings.aspect);
        f!(settings.filter);
        f!(settings.region);
        f!(engine);
        f!(fit);
        f!(resample);
        f!(region);
        f!(region_on);
        f!(crop);
        f!(speed);
        f!(looping);
        f!(overlay);
    }
}

fn model_label(p: &Path) -> String {
    match p.file_stem().and_then(|s| s.to_str()) {
        Some("lazarus_v1.0") => "Lazarus v1.0".into(),
        Some("v19_base_full") => "v19 base (full)".into(),
        _ => file_name(p),
    }
}

enum Input {
    None,
    Live(Stream),
    Media(Media),
}

pub struct LiveApp {
    args: Args,
    repo: PathBuf,
    python: String,
    worker: Worker,
    saved: Saved,
    win_size: Option<(u32, u32)>,
    wake: Arc<dyn Fn() + Send + Sync>,
    settings: Settings,
    sent: Settings,
    draft: Draft,
    draft_base: Draft,
    ready: bool,
    dead: bool,
    status: String,
    device_info: String,
    devices: Vec<(String, String)>,
    weights: Vec<PathBuf>,
    input: Input,
    generation: u32,
    frame: Option<Arc<Output>>,
    pending: Arc<Mutex<Pending>>,
    raw_shown: Option<Arc<Raw>>,
    view: View,
    /// View shown before Original was selected, restored by the O key.
    prev_view: View,
    last_view: View,
    /// True while Original pauses inference.
    infer_paused: bool,
    fit: Fit,
    split: f32,
    fullscreen: bool,
    drawer: bool,
    tab: Tab,
    overlay: bool,
    region: Option<[f32; 4]>,
    region_on: bool,
    selecting: bool,
    drag: Option<(R, Pos2)>,
    resample: bool,
    captures: Vec<Device>,
    cap_idx: usize,
    cap_mode: String,
    crop: Crop,
    stats: Stats,
    last_ui: Option<Instant>,
    notice: Option<(String, bool, Instant)>,
    hint_until: Option<Instant>,
    out_dir: PathBuf,
    recorder: Option<Arc<Mutex<Option<Recorder>>>>,
    rec_side: bool,
    jobs_tx: Sender<Job>,
    jobs_rx: Receiver<Job>,
    dialog_open: Arc<AtomicBool>,
    seek_drag: Option<u64>,
    started: Option<Instant>,
    launched: Instant,
    bench_reset: bool,
    shot_requested: bool,
    shot_done: Arc<AtomicBool>,
    adapter: String,
    speed: f64,
    looping: bool,
}

fn output_label(o: &str) -> &str {
    match o {
        "native" => "Native",
        "1440p" => "1440p (2K)",
        "2160p" => "2160p (4K)",
        x => x,
    }
}

fn fmt_time(frames: u64, fps: f64) -> String {
    let s = (frames as f64 / fps.max(1.0)) as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.display().to_string())
}

impl LiveApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        args: Args,
        repo: PathBuf,
        python: String,
        saved: Saved,
    ) -> anyhow::Result<Self> {
        let rs = cc
            .wgpu_render_state
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("wgpu renderer unavailable"))?;
        render::init(rs);
        let info = rs.adapter.get_info();
        let adapter = format!("{} ({:?})", info.name, info.backend);
        eprintln!("[lazarus-live] renderer: {adapter}");
        crate::theme::apply(&cc.egui_ctx);
        let ctx = cc.egui_ctx.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        let shm = Arc::new(crate::shm::Shm::create()?);
        let mut worker = Worker::start(args.engine, &repo, &python, shm, wake.clone())?;
        let region = args.region.as_ref().map(|r| [r[0], r[1], r[2], r[3]]);
        let weights_arg = args
            .weights
            .as_ref()
            .map(|p| p.canonicalize().unwrap_or(p.clone()).display().to_string());
        let settings = Settings {
            pipeline: args.pipeline.clone(),
            scene_mode: args.scene_mode.clone(),
            window: args.window,
            grid: args.grid.clone(),
            post_filter: args.post_filter,
            temporal: args.temporal,
            weights: weights_arg,
            device: args.device.clone(),
            output: args.output.clone(),
            aspect: args.aspect.clone(),
            filter: args.filter.clone(),
            region,
        };
        worker.configure(&settings);
        let mut weights: Vec<PathBuf> = std::fs::read_dir(repo.join("weights"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| e == "pt" || (e == "onnx" && !p.with_extension("pt").exists()))
            })
            .collect();
        weights.sort();
        let (jobs_tx, jobs_rx) = channel();
        let tab = match args.settings.as_deref() {
            Some("source") => Tab::Source,
            Some("tools") => Tab::Tools,
            _ => Tab::Image,
        };
        let crop = args
            .crop
            .as_ref()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .unwrap_or_else(|| crop::default_crop(1280, 720));
        let resample0 = saved.resample.unwrap_or(true);
        let mut app = LiveApp {
            repo,
            python,
            worker,
            resample: resample0,
            saved,
            win_size: None,
            wake,
            draft: Draft {
                settings: settings.clone(),
                engine: args.engine,
                fit: args.fit,
                resample: resample0,
                region,
                region_on: true,
                crop,
                speed: 1.0,
                looping: false,
                overlay: args.stats,
            },
            draft_base: Draft {
                settings: settings.clone(),
                engine: args.engine,
                fit: args.fit,
                resample: resample0,
                region,
                region_on: true,
                crop,
                speed: 1.0,
                looping: false,
                overlay: args.stats,
            },
            sent: settings.clone(),
            settings,
            ready: false,
            dead: false,
            status: "Loading model...".into(),
            device_info: String::new(),
            devices: Vec::new(),
            weights,
            input: Input::None,
            generation: 0,
            frame: None,
            pending: Default::default(),
            raw_shown: None,
            view: args.view,
            prev_view: View::Output,
            last_view: args.view,
            infer_paused: false,
            fit: args.fit,
            split: 0.5,
            fullscreen: args.fullscreen,
            drawer: args.settings.is_some(),
            tab,
            overlay: args.stats,
            region,
            region_on: true,
            selecting: false,
            drag: None,
            captures: Vec::new(),
            cap_idx: 0,
            cap_mode: String::new(),
            crop,
            stats: Stats::default(),
            last_ui: None,
            notice: None,
            hint_until: None,
            out_dir: args.snapshot_dir.clone().unwrap_or_else(save::default_dir),
            recorder: None,
            rec_side: false,
            jobs_tx,
            jobs_rx,
            dialog_open: Default::default(),
            seek_drag: None,
            started: None,
            launched: Instant::now(),
            bench_reset: false,
            shot_requested: false,
            shot_done: Default::default(),
            adapter,
            speed: 1.0,
            looping: false,
            args,
        };
        let cap = app.args.capture.clone();
        app.refresh_captures(cap.as_deref());
        if let Some(m) = app.args.mode.clone() {
            let known = app.saved.mode.as_deref() != Some(m.as_str())
                || app
                    .captures
                    .get(app.cap_idx)
                    .is_some_and(|d| d.modes.iter().any(|x| x.label() == m));
            if known {
                app.cap_mode = m;
            } else if app.saved.crop.is_some() {
                app.args.crop = None;
            }
        }
        if let Some(p) = app.args.path.clone() {
            app.open_media(&p);
            if app.args.autoplay || app.args.bench || app.args.screenshot.is_some() {
                if let Input::Media(m) = &app.input {
                    m.play(true);
                    m.ctl.lock().unwrap().looping = app.args.bench;
                }
            }
        } else if cap.is_some() {
            app.start_capture();
        }
        Ok(app)
    }

    fn switch_engine(&mut self, kind: EngineKind) {
        if kind == self.worker.kind {
            return;
        }
        self.stop_recording();
        let shm = self.worker.shm.clone();
        // Stop the old engine before the new one reads from the same ring.
        self.worker.shutdown();
        let next = Worker::start(
            kind,
            &self.repo,
            &self.python,
            shm.clone(),
            self.wake.clone(),
        )
        .or_else(|e| {
            self.notify(e.to_string(), true);
            Worker::start(
                EngineKind::Rust,
                &self.repo,
                &self.python,
                shm,
                self.wake.clone(),
            )
        });
        match next {
            Ok(w) => self.worker = w,
            Err(e) => {
                self.dead = true;
                return self.notify(e.to_string(), true);
            }
        }
        if self.worker.kind == EngineKind::Python
            && let Some(w) = self.settings.weights.clone()
            && w.ends_with(".onnx")
        {
            let pt = Path::new(&w).with_extension("pt");
            self.settings.weights = pt.is_file().then(|| pt.display().to_string());
        }
        self.ready = false;
        self.dead = false;
        self.status = "Loading model...".into();
        self.stats = Stats::default();
        self.sent = self.settings.clone();
        self.worker.configure(&self.settings);
        if let Input::Media(m) = &self.input {
            let mut c = m.ctl.lock().unwrap();
            c.seek = Some(c.index);
            c.force = true;
        }
    }

    fn save_config(&mut self) {
        if self.args.no_config {
            return;
        }
        let mut settings = self.settings.clone();
        settings.region = None;
        // The default device is detected again on every launch.
        if settings.device.as_deref() == Some("cuda:0") {
            settings.device = None;
        }
        let mut s = Saved {
            settings,
            engine: Some(self.worker.kind),
            view: config::name_of(&self.view),
            fit: config::name_of(&self.fit),
            stats: self.overlay,
            resample: Some(self.resample),
            size: self.win_size.or(self.saved.size),
            version: config::VERSION,
            ..self.saved.clone()
        };
        if let Input::Live(_) = &self.input
            && let Some(d) = self.captures.get(self.cap_idx)
            && d.path.starts_with("/dev/video")
        {
            s.capture = Some(d.path.clone());
            s.mode = Some(self.cap_mode.clone());
            s.crop = Some(self.crop);
        }
        if let Err(e) = config::save(&s) {
            eprintln!("[lazarus-live] cannot save settings: {e}");
        }
    }

    fn notify(&mut self, text: impl Into<String>, error: bool) {
        let text = text.into();
        if error {
            eprintln!("[lazarus-live] {text}");
        }
        self.notice = Some((
            text,
            error,
            Instant::now() + Duration::from_millis(if error { 6000 } else { 3500 }),
        ));
    }

    fn refresh_captures(&mut self, select: Option<&str>) {
        let simulated: Vec<Device> = self
            .captures
            .iter()
            .filter(|d| !d.path.starts_with("/dev/video"))
            .cloned()
            .collect();
        self.captures = v4l2::list_devices();
        self.captures.extend(simulated);
        if let Some(s) = select.filter(|s| *s != "auto" && !s.starts_with("/dev/video")) {
            if !self.captures.iter().any(|d| d.path == s) {
                self.captures.push(Device {
                    path: s.into(),
                    name: format!("Simulated: {}", file_name(Path::new(s))),
                    bus: String::new(),
                    modes: Vec::new(),
                    warning: None,
                });
            }
        }
        self.cap_idx = select
            .and_then(|s| self.captures.iter().position(|d| d.path == s))
            .unwrap_or(0);
        self.pick_mode();
    }

    fn pick_mode(&mut self) {
        self.cap_mode = match self.captures.get(self.cap_idx) {
            Some(d) if !d.modes.is_empty() => v4l2::preferred_mode(&d.modes).label(),
            Some(_) => String::new(),
            None => String::new(),
        };
    }

    fn stop_input(&mut self) {
        self.stop_recording();
        self.input = Input::None;
        self.raw_shown = None;
    }

    fn start_capture(&mut self) {
        let Some(d) = self.captures.get(self.cap_idx).cloned() else {
            self.drawer = true;
            self.tab = Tab::Source;
            self.notify(
                "No capture device found. Connect one and press Refresh, or simulate from a file.",
                true,
            );
            return;
        };
        let spec = if d.path.starts_with("/dev/video") {
            match Mode::parse(&self.cap_mode) {
                Ok(mode) => SourceSpec::Device {
                    path: d.path.clone(),
                    mode,
                },
                Err(e) => return self.notify(e.to_string(), true),
            }
        } else {
            SourceSpec::File {
                path: d.path.clone(),
                simulate: self.args.simulate,
                pace: !self.args.no_pace,
            }
        };
        self.stop_input();
        self.generation += 1;
        let explicit = self.args.crop.take().map(|c| [c[0], c[1], c[2], c[3]]);
        match Stream::start(
            &spec,
            explicit,
            self.worker.shm.clone(),
            self.generation,
            self.wake.clone(),
        ) {
            Ok(s) => {
                if std::mem::take(&mut self.args.grid_input) {
                    s.set_crop(crop::grid_crop(s.mode.width, s.mode.height));
                }
                self.crop = s.crop();
                self.stats = Stats::default();
                self.frame = None;
                self.input = Input::Live(s);
            }
            Err(e) => self.notify(e.to_string(), true),
        }
    }

    fn open_media(&mut self, path: &Path) {
        self.stop_input();
        self.generation += 1;
        match Media::open(
            path,
            self.resample,
            self.worker.shm.clone(),
            self.generation,
            self.wake.clone(),
        ) {
            Ok(m) => {
                {
                    let mut c = m.ctl.lock().unwrap();
                    c.speed = self.speed;
                    c.looping = self.looping;
                }
                self.stats = Stats::default();
                self.frame = None;
                self.input = Input::Media(m);
            }
            Err(e) => self.notify(e.to_string(), true),
        }
    }

    fn dialog(&self, kind: &'static str) {
        if self.dialog_open.swap(true, Ordering::SeqCst) {
            return;
        }
        let (tx, flag, wake) = (
            self.jobs_tx.clone(),
            self.dialog_open.clone(),
            self.wake.clone(),
        );
        let wdir = self.repo.join("weights");
        std::thread::spawn(move || {
            let d = rfd::FileDialog::new();
            let job = match kind {
                "video" => d
                    .set_title("Open video")
                    .add_filter("Video", &media::VIDEO_EXT)
                    .pick_file()
                    .map(Job::Open),
                "folder" => d
                    .set_title("Open folder of frames")
                    .pick_folder()
                    .map(Job::Open),
                "simulate" => d
                    .set_title("Simulate a capture device from a video")
                    .add_filter("Video", &media::VIDEO_EXT)
                    .pick_file()
                    .map(Job::Simulate),
                _ => d
                    .set_title("Load weights")
                    .set_directory(wdir)
                    .add_filter("Weights", &["pt", "pth", "onnx"])
                    .pick_file()
                    .map(Job::Weights),
            };
            flag.store(false, Ordering::SeqCst);
            if let Some(j) = job {
                let _ = tx.send(j);
                wake();
            }
        });
    }

    fn toggle_play(&mut self) {
        match &self.input {
            Input::Media(m) => m.play(!m.playing()),
            Input::Live(s) => {
                let p = !s.shared.paused.load(Ordering::Relaxed);
                s.shared.paused.store(p, Ordering::Relaxed);
            }
            Input::None => self.dialog("video"),
        }
    }

    fn step(&mut self, d: i64) {
        if let Input::Media(m) = &self.input {
            m.play(false);
            let i = m.ctl.lock().unwrap().index as i64;
            m.seek((i + d).max(0) as u64);
        }
    }

    fn snapshot(&mut self) {
        let Some(f) = self.frame.clone() else {
            return self.notify("Nothing to save yet", false);
        };
        let raw = match &self.input {
            Input::Live(s) => s.raw_for(f.frame_id),
            _ => None,
        };
        let source = match &self.input {
            Input::Live(s) => s.label.clone(),
            Input::Media(m) => m.label.clone(),
            Input::None => String::new(),
        };
        let info = json!({
            "source": source, "frame": f.frame_id, "settings": self.settings, "device": self.device_info,
            "crop_x0_x1_y0_y1": raw.as_ref().map(|_| self.crop),
        });
        let (dir, tx, wake) = (
            self.out_dir.clone(),
            self.jobs_tx.clone(),
            self.wake.clone(),
        );
        std::thread::spawn(move || {
            let job = match save::snapshot(&dir, &f, raw.as_deref(), info) {
                Ok(p) => Job::Notice(format!("Saved {}", p.display()), false),
                Err(e) => Job::Notice(e.to_string(), true),
            };
            let _ = tx.send(job);
            wake();
        });
    }

    fn toggle_recording(&mut self, side: bool) {
        if self.recorder.is_some() {
            let same = self.rec_side == side;
            self.stop_recording();
            if same {
                return;
            }
        }
        let fps = match &self.input {
            Input::Live(_) => {
                let f = self.stats.rate.fps();
                if f > 1.0 { f } else { 15.0 }
            }
            Input::Media(m) => m.fps,
            Input::None => {
                return self.notify("Start a capture or open a video before recording", true);
            }
        };
        let name = format!(
            "recording_{}_{}.mp4",
            save::timestamp(),
            if side { "side_by_side" } else { "output" }
        );
        match Recorder::start(self.out_dir.join(name), fps, side) {
            Ok(r) => {
                let slot = Arc::new(Mutex::new(Some(r)));
                let t = slot.clone();
                let generation = self.generation;
                *self.worker.tap.lock().unwrap() = Some(Box::new(move |o: &Arc<Output>| {
                    if !o.redecoded && o.generation >> 12 == generation & 0xfffff {
                        if let Some(r) = t.lock().unwrap().as_mut() {
                            r.put(o.clone());
                        }
                    }
                }));
                self.recorder = Some(slot);
                self.rec_side = side;
            }
            Err(e) => self.notify(e.to_string(), true),
        }
    }

    fn stop_recording(&mut self) {
        *self.worker.tap.lock().unwrap() = None;
        if let Some(r) = self.recorder.take().and_then(|s| s.lock().unwrap().take()) {
            let (tx, wake) = (self.jobs_tx.clone(), self.wake.clone());
            std::thread::spawn(move || {
                let path = r.path.clone();
                let job = match r.finish() {
                    Ok(0) => Job::Notice("No frames were recorded".into(), false),
                    Ok(n) => Job::Notice(format!("Saved {n} frames to {}", path.display()), false),
                    Err(e) => Job::Notice(e.to_string(), true),
                };
                let _ = tx.send(job);
                wake();
            });
        }
    }

    fn set_fullscreen(&mut self, ctx: &egui::Context, on: bool) {
        self.fullscreen = on;
        self.selecting = false;
        self.drag = None;
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
        self.hint_until = on.then(|| Instant::now() + Duration::from_secs(2));
    }

    fn poll(&mut self) {
        while let Ok(ev) = self.worker.events.try_recv() {
            self.on_event(ev);
        }
        while let Ok(j) = self.jobs_rx.try_recv() {
            match j {
                Job::Notice(t, e) => self.notify(t, e),
                Job::Open(p) => self.open_media(&p),
                Job::Simulate(p) => {
                    self.refresh_captures(Some(&p.display().to_string()));
                    self.start_capture();
                }
                Job::Weights(p) => {
                    if !self.weights.contains(&p) {
                        self.weights.push(p.clone());
                    }
                    self.draft.settings.weights = Some(p.display().to_string());
                    self.drawer = true;
                }
            }
        }
        let err = match &self.input {
            Input::Live(s) => s.shared.error.lock().unwrap().take(),
            Input::Media(m) => m.ctl.lock().unwrap().error.take(),
            Input::None => None,
        };
        if let Some(e) = err {
            self.stop_input();
            self.notify(e, true);
        }
        if let Some(o) = self.worker.take().map(|o| self.restamp(&o)) {
            if o.generation >> 12 == self.generation & 0xfffff && !matches!(self.input, Input::None)
            {
                let now = now_ns();
                if !o.redecoded {
                    self.stats.frames += 1;
                    if self.stats.frames > 3 {
                        self.stats.inf.add(o.timing[0]);
                        self.stats.pre.add(o.timing[1]);
                        self.stats.post.add(o.timing[2]);
                        self.stats
                            .latency
                            .add(now.saturating_sub(o.t_cap) as f32 / 1e6);
                        self.stats
                            .worker_latency
                            .add(o.t_done.saturating_sub(o.t_cap) as f32 / 1e6);
                        self.stats.rate.tick(now);
                    }
                }
                let mut p = self.pending.lock().unwrap();
                p.uploads.retain(|u| u.slot == render::TEX_RAW as usize);
                let (w, h) = (GRID_W as u32, GRID_H as u32);
                p.uploads.push(Upload {
                    slot: 0,
                    width: w,
                    height: h,
                    data: o.input.clone(),
                });
                p.uploads.push(Upload {
                    slot: 1,
                    width: w,
                    height: h,
                    data: o.native.clone(),
                });
                drop(p);
                self.frame = Some(o);
                self.started.get_or_insert_with(Instant::now);
            }
        }
        if self.view != self.last_view {
            if self.view == View::Original && self.last_view != View::Original {
                self.prev_view = self.last_view;
            }
            self.last_view = self.view;
        }
        let original = self.view == View::Original;
        // Applied on every poll so a newly started source follows the current view.
        self.infer_paused = original;
        {
            match &self.input {
                Input::Live(st) => st.set_feed(!original),
                Input::Media(m) => m.set_feed(!original),
                Input::None => {}
            }
        }
        let want = original || (self.view == View::CaptureCrop && !self.fullscreen);
        let raw = match &self.input {
            Input::Live(st) => {
                st.shared.keep_raw.store(want, Ordering::Relaxed);
                st.shared.raw.lock().unwrap().clone()
            }
            Input::Media(m) if original => m.raw(),
            _ => None,
        };
        if want {
            if let Some(r) = raw {
                if self.raw_shown.as_ref().is_none_or(|o| o.id != r.id) {
                    let data = Arc::new(save::rgb_to_rgba(&r.rgb));
                    let mut p = self.pending.lock().unwrap();
                    p.uploads.retain(|u| u.slot != render::TEX_RAW as usize);
                    p.uploads.push(Upload {
                        slot: render::TEX_RAW as usize,
                        width: r.width,
                        height: r.height,
                        data,
                    });
                    self.raw_shown = Some(r);
                }
            }
        }
    }

    fn on_event(&mut self, ev: Value) {
        let text = || ev["text"].as_str().unwrap_or("").to_string();
        match ev["event"].as_str().unwrap_or("") {
            "status" => self.status = text(),
            "ready" => {
                self.ready = true;
                self.status.clear();
                let dev = ev["device"].as_str().unwrap_or("").to_string();
                self.device_info = format!("{} {}", dev, ev["precision"].as_str().unwrap_or(""));
                self.devices = ev["devices"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|d| {
                        (
                            d["id"].as_str().unwrap_or("").to_string(),
                            d["label"]
                                .as_str()
                                .unwrap_or("")
                                .replace("NVIDIA GeForce ", "")
                                .split(" (")
                                .next()
                                .unwrap_or("")
                                .to_string(),
                        )
                    })
                    .collect();
                let w = PathBuf::from(ev["weights"].as_str().unwrap_or(""));
                if !self.weights.contains(&w) {
                    self.weights.push(w.clone());
                }
                // Adopt the resolved defaults without triggering a rebuild.
                if self.sent.device.is_none() && self.settings.device.is_none() {
                    self.sent.device = Some(dev.clone());
                    self.settings.device = Some(dev);
                }
                if self.sent.weights.is_none() && self.settings.weights.is_none() {
                    let ws = w.display().to_string();
                    self.sent.weights = Some(ws.clone());
                    self.settings.weights = Some(ws);
                }
            }
            "settings" => {
                if let Ok(mut s) = serde_json::from_value::<Settings>(ev["settings"].clone()) {
                    s.device = s.device.or(self.sent.device.clone());
                    s.weights = s.weights.or(self.sent.weights.clone());
                    self.sent = s.clone();
                    self.settings = s;
                }
            }
            "error" => {
                if !self.ready {
                    self.status = "The model could not be loaded".into();
                }
                self.notify(text(), true);
            }
            "exited" => {
                self.dead = true;
                self.status = "The inference worker stopped".into();
                self.notify(
                    "The inference worker stopped. Check the log for details.",
                    true,
                );
            }
            _ => {}
        }
    }

    fn restamp(&self, o: &Arc<Output>) -> Arc<Output> {
        let idx = |list: &[&str], v: &str| list.iter().position(|x| *x == v).unwrap_or(0);
        let (out, asp, fil) = (
            idx(&OUTPUTS, &self.settings.output),
            idx(&ASPECTS, &self.settings.aspect),
            idx(&FILTERS, &self.settings.filter),
        );
        if (o.output, o.aspect, o.filter) == (out, asp, fil) {
            return o.clone();
        }
        Arc::new(Output {
            output: out,
            aspect: asp,
            filter: fil,
            ..(**o).clone()
        })
    }

    fn applied(&self) -> Draft {
        Draft {
            settings: self.settings.clone(),
            engine: self.worker.kind,
            fit: self.fit,
            resample: self.resample,
            region: self.region,
            region_on: self.region_on,
            crop: self.crop,
            speed: self.speed,
            looping: self.looping,
            overlay: self.overlay,
        }
    }

    fn follow_applied(&mut self) {
        let now = self.applied();
        if now != self.draft_base {
            self.draft.follow(&self.draft_base, &now);
            self.draft_base = now;
        }
    }

    fn apply_draft(&mut self) {
        let d = self.draft.clone();
        if d.crop != self.crop && !crop::valid_crop(&d.crop) {
            return self.notify("Crop must be at least 16 pixels wide and high", true);
        }
        let reload = d.settings.weights != self.settings.weights
            || d.settings.device != self.settings.device;
        self.settings = d.settings;
        self.fit = d.fit;
        self.resample = d.resample;
        self.region = d.region;
        self.region_on = d.region_on;
        self.settings.region = if self.region_on { self.region } else { None };
        self.overlay = d.overlay;
        self.speed = d.speed;
        self.looping = d.looping;
        if d.crop != self.crop {
            self.apply_crop(d.crop);
        }
        if let Input::Media(m) = &self.input {
            let mut c = m.ctl.lock().unwrap();
            c.speed = self.speed;
            c.looping = self.looping;
        }
        if d.engine != self.worker.kind {
            self.switch_engine(d.engine);
        } else {
            if reload {
                self.status = "Loading model...".into();
                self.stats = Stats::default();
                if let Input::Media(m) = &self.input {
                    let mut c = m.ctl.lock().unwrap();
                    c.seek = Some(c.index);
                    c.force = true;
                }
            }
            self.sent = self.settings.clone();
            self.worker.configure(&self.settings);
        }
        self.save_config();
        self.draft = self.applied();
        self.draft_base = self.draft.clone();
        self.notify("Settings applied", false);
    }

    fn revert_draft(&mut self) {
        self.draft = self.applied();
        self.draft_base = self.draft.clone();
        self.selecting = false;
    }

    fn sync_settings(&mut self) {
        self.follow_applied();
        if let Some(f) = &self.frame {
            self.frame = Some(self.restamp(f));
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F11)) {
            self.set_fullscreen(ctx, !self.fullscreen);
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::S)) {
            self.snapshot();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::O)) {
            self.dialog("video");
        }
        if ctx.egui_wants_keyboard_input()
            && ctx.memory(|m| m.focused()).is_some()
            && ctx.text_edit_focused()
        {
            return;
        }
        if ctx.any_popup_open() {
            return;
        }
        let pressed = |k: Key| ctx.input_mut(|i| i.consume_key(Modifiers::NONE, k));
        if pressed(Key::Escape) {
            if self.fullscreen {
                self.set_fullscreen(ctx, false);
            } else if self.selecting {
                self.selecting = false;
                self.drag = None;
            } else {
                self.drawer = false;
            }
        }
        if pressed(Key::F) {
            self.set_fullscreen(ctx, !self.fullscreen);
        }
        if pressed(Key::Space) {
            self.toggle_play();
        }
        if pressed(Key::O) {
            self.view = if self.view == View::Original {
                self.prev_view
            } else {
                View::Original
            };
        }
        if pressed(Key::I) {
            self.overlay = !self.overlay;
        }
        if pressed(Key::ArrowLeft) {
            self.step(-1);
        }
        if pressed(Key::ArrowRight) {
            self.step(1);
        }
        if !self.fullscreen {
            if pressed(Key::S) {
                self.drawer = !self.drawer;
            }
            if pressed(Key::V) {
                let i = View::ALL.iter().position(|v| *v == self.view).unwrap_or(0);
                self.view = View::ALL[(i + 1) % View::ALL.len()];
            }
        }
    }

    fn stats_lines(&self) -> Vec<(&'static str, String)> {
        let s = &self.stats;
        let mut l = vec![
            ("Engine", self.worker.kind.label().to_string()),
            ("Device", self.device_info.clone()),
        ];
        if self.view == View::Original {
            l.push(("View", "Original (raw source)".into()));
            l.push(("Inference", "paused (Original)".into()));
            if let Some(r) = &self.raw_shown {
                l.push(("Source", format!("{}x{}", r.width, r.height)));
            }
            return l;
        }
        if let Some(f) = &self.frame {
            let (w, h) = crate::scale::final_size(f);
            l.push(("Output", format!("{w}x{h}")));
        }
        match &self.input {
            Input::Live(st) => {
                l.push(("Capture", st.mode.label()));
                l.push((
                    "Capture fps",
                    format!("{:.1}", st.shared.rate.lock().unwrap().fps()),
                ));
            }
            Input::Media(m) => l.push((
                "Media",
                format!("{}x{} @ {:.2} fps", m.size.0, m.size.1, m.fps),
            )),
            Input::None => {}
        }
        l.push(("Processed fps", format!("{:.1}", s.rate.fps())));
        l.push((
            "Latency",
            format!("{:.1} ms  p95 {:.1}", s.latency.mean(), s.latency.p95()),
        ));
        l.push((
            "Inference",
            format!("{:.1} ms  p95 {:.1}", s.inf.mean(), s.inf.p95()),
        ));
        l.push((
            "Pre / post",
            format!("{:.2} / {:.2} ms", s.pre.mean(), s.post.mean()),
        ));
        l.push(("Upload", format!("{:.2} ms", s.upload.mean())));
        l.push((
            "UI frame",
            format!("{:.2} ms  p95 {:.2}", s.ui.mean(), s.ui.p95()),
        ));
        l.push((
            "Redraw",
            format!("{:.1} /s", 1000.0 / s.interval.mean().max(1e-3)),
        ));
        l
    }

    fn automation(&mut self, ctx: &egui::Context) {
        if !self.args.bench && self.args.screenshot.is_none() {
            return;
        }
        if self.args.bench {
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if self.dead {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        let Some(t0) = self.started else {
            if self.launched.elapsed() > Duration::from_secs(60) {
                eprintln!("[lazarus-live] no frame arrived");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        };
        let el = t0.elapsed().as_secs_f64();
        if self.args.bench {
            if !self.bench_reset && el > 2.0 {
                self.bench_reset = true;
                let frames = self.stats.frames;
                self.stats = Stats {
                    frames,
                    ..Default::default()
                };
            }
            if el > self.args.seconds + 2.0 {
                let s = &self.stats;
                let cap = match &self.input {
                    Input::Live(st) => st.shared.rate.lock().unwrap().fps(),
                    _ => 0.0,
                };
                println!(
                    "BENCH {}",
                    json!({
                        "renderer": self.adapter, "engine": self.worker.kind.label(), "device": self.device_info, "output": self.settings.output, "view": self.view.label(),
                        "capture_fps": cap, "processed_fps": s.rate.fps(), "samples": s.latency.0.len(),
                        "latency_ms": s.latency.mean(), "latency_p95": s.latency.p95(), "worker_latency_ms": s.worker_latency.mean(),
                        "inference_ms": s.inf.mean(), "pre_ms": s.pre.mean(), "post_ms": s.post.mean(),
                        "upload_ms": s.upload.mean(), "upload_p95": s.upload.p95(),
                        "ui_frame_ms": s.ui.mean(), "ui_frame_p95": s.ui.p95(),
                        "frame_interval_ms": s.interval.mean(), "frame_interval_p95": s.interval.p95(),
                    })
                );
                self.args.bench = false;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        }
        if let Some(path) = self.args.screenshot.clone() {
            if !self.shot_requested && el > self.args.seconds {
                self.shot_requested = true;
                let done = self.shot_done.clone();
                let c = ctx.clone();
                ctx.request_screenshot(move |img| {
                    let [w, h] = img.resolution();
                    if let Err(e) =
                        save::write_png(&path, w as u32, h as u32, &save::rgba_to_rgb(img.as_raw()))
                    {
                        eprintln!("{e}");
                    } else {
                        println!("[screenshot] {}", path.display());
                    }
                    done.store(true, Ordering::SeqCst);
                    c.request_repaint();
                });
            }
            if self.shot_done.load(Ordering::SeqCst) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}

impl eframe::App for LiveApp {
    fn clear_color(&self, _v: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let now = Instant::now();
        if let Some(prev) = self.last_ui {
            let dt = (now - prev).as_secs_f32() * 1000.0;
            if dt < 500.0 {
                self.stats.interval.add(dt);
            }
        }
        self.last_ui = Some(now);
        if let Some(c) = frame.info().cpu_usage {
            self.stats.ui.add(c * 1000.0);
        }
        let up = std::mem::take(&mut self.pending.lock().unwrap().upload_ms);
        if up > 0.0 {
            self.stats.upload.add(up);
        }
        if !self.fullscreen
            && let Some(r) = ctx.input(|i| i.viewport().inner_rect)
        {
            self.win_size = Some((r.width().round() as u32, r.height().round() as u32));
        }
        self.poll();
        self.automation(ctx);
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.keys(&ctx);
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(p) = dropped {
            self.open_media(&p);
        }
        if !self.fullscreen {
            egui::Panel::bottom("bar")
                .resizable(false)
                .frame(
                    egui::Frame::NONE
                        .fill(BG)
                        .inner_margin(egui::Margin::symmetric(12, 8)),
                )
                .show(ui, |ui| self.bar(ui));
            if self.drawer {
                egui::Panel::right("settings")
                    .resizable(false)
                    .exact_size(350.0)
                    .frame(
                        egui::Frame::NONE
                            .fill(BG)
                            .inner_margin(egui::Margin::symmetric(16, 12)),
                    )
                    .show(ui, |ui| self.settings_panel(ui));
            }
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ui, |ui| self.stage(ui));
        self.sync_settings();
        if let Some((_, _, until)) = &self.notice {
            let now = Instant::now();
            if now >= *until {
                self.notice = None;
            } else {
                ctx.request_repaint_after(*until - now);
            }
        }
        if self.drawer || self.overlay || !matches!(self.input, Input::None) {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    fn on_exit(&mut self) {
        self.save_config();
        *self.worker.tap.lock().unwrap() = None;
        if let Some(r) = self.recorder.take().and_then(|s| s.lock().unwrap().take()) {
            let _ = r.finish();
        }
        self.input = Input::None;
    }
}

fn primary(text: &str) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text.to_string()).color(Color32::WHITE))
        .fill(ACCENT)
        .stroke(Stroke::new(1.0, ACCENT))
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(6.0);
    ui.label(
        RichText::new(title)
            .family(heading_family())
            .size(15.0)
            .color(FG),
    );
    ui.add_space(2.0);
}

fn divider(ui: &mut Ui) {
    ui.add_space(8.0);
    ui.separator();
}

fn muted(ui: &mut Ui, text: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(text.into()).color(MUTED).size(13.0)).wrap());
}

const FIELD_W: f32 = 204.0;

fn row<T>(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui) -> T) -> T {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            vec2(96.0, 28.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.set_min_width(96.0);
                ui.label(RichText::new(label).color(MUTED));
            },
        );
        add(ui)
    })
    .inner
}

fn choice(ui: &mut Ui, label: &str, value: &mut String, options: &[(&str, &str)]) {
    row(ui, label, |ui| {
        let shown = options
            .iter()
            .find(|o| o.0 == value)
            .map(|o| o.1)
            .unwrap_or(value.as_str())
            .to_string();
        egui::ComboBox::from_id_salt(label)
            .selected_text(shown)
            .width(FIELD_W)
            .truncate()
            .show_ui(ui, |ui| {
                for (v, l) in options {
                    ui.selectable_value(value, v.to_string(), *l);
                }
            });
    });
}

fn wide(ui: &mut Ui, b: egui::Button<'_>) -> egui::Response {
    ui.add_sized([ui.available_width(), 30.0], b)
}

impl LiveApp {
    fn bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            ui.menu_button("Open", |ui| {
                ui.set_min_width(200.0);
                if ui.button("Capture device").clicked() {
                    self.drawer = true;
                    self.tab = Tab::Source;
                    ui.close();
                }
                if ui.button("Simulate capture from file...").clicked() {
                    self.dialog("simulate");
                    ui.close();
                }
                ui.separator();
                if ui.button("Video file...").clicked() {
                    self.dialog("video");
                    ui.close();
                }
                if ui.button("Folder of frames...").clicked() {
                    self.dialog("folder");
                    ui.close();
                }
            })
            .response
            .on_hover_text("Open a source (Ctrl+O)");

            let (label, active) = match &self.input {
                Input::Media(m) => (if m.playing() { "Pause" } else { "Play" }, true),
                Input::Live(s) => (
                    if s.shared.paused.load(Ordering::Relaxed) {
                        "Resume"
                    } else {
                        "Pause"
                    },
                    true,
                ),
                Input::None => ("Play", false),
            };
            if ui
                .add_enabled(active, primary(label).min_size(vec2(78.0, 28.0)))
                .on_hover_text("Play or pause (Space)")
                .clicked()
            {
                self.toggle_play();
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button("Fullscreen")
                    .on_hover_text("Fullscreen (F or F11)")
                    .clicked()
                {
                    self.set_fullscreen(&ctx, true);
                }
                let sb = if self.drawer {
                    primary("Settings")
                } else {
                    egui::Button::new("Settings")
                };
                if ui.add(sb).on_hover_text("Settings (S)").clicked() {
                    self.drawer = !self.drawer;
                }
                egui::ComboBox::from_id_salt("view")
                    .selected_text(self.view.label())
                    .width(130.0)
                    .show_ui(ui, |ui| {
                        for v in View::ALL {
                            ui.selectable_value(&mut self.view, v, v.label());
                        }
                    });
                ui.label(RichText::new("View").color(MUTED));
                ui.add_space(8.0);
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    self.transport(ui)
                });
            });
        });
    }

    fn transport(&mut self, ui: &mut Ui) {
        let rec = self.recorder.is_some();
        match &self.input {
            Input::Live(s) => {
                let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                ui.painter().circle_filled(
                    r.center(),
                    4.0,
                    if s.shared.paused.load(Ordering::Relaxed) {
                        MUTED
                    } else {
                        ACCENT_LIGHT
                    },
                );
                ui.label(RichText::new("LIVE").family(heading_family()).color(FG));
                let text = format!(
                    "{}   {:.0} fps in   {:.1} fps out   {:.0} ms",
                    s.label,
                    s.shared.rate.lock().unwrap().fps(),
                    self.stats.rate.fps(),
                    self.stats.latency.mean()
                );
                ui.add(egui::Label::new(RichText::new(text).color(MUTED)).truncate());
            }
            Input::Media(m) => {
                let idx = self.frame.as_ref().map(|f| f.frame_id).unwrap_or(0);
                let shown = self.seek_drag.unwrap_or(idx);
                let w = (ui.available_width() - 110.0).max(60.0);
                let (rect, resp) = ui.allocate_exact_size(vec2(w, 28.0), Sense::click_and_drag());
                let count = m.count.max(1);
                let frac = if count > 1 {
                    shown as f32 / (count - 1) as f32
                } else {
                    0.0
                };
                let track = Rect::from_center_size(rect.center(), vec2(rect.width(), 4.0));
                let p = ui.painter();
                p.rect_filled(track, 2, BORDER);
                let x = track.left() + track.width() * frac.clamp(0.0, 1.0);
                p.rect_filled(
                    Rect::from_min_max(track.min, pos2(x, track.max.y)),
                    2,
                    ACCENT,
                );
                p.circle_filled(
                    pos2(x, track.center().y),
                    if resp.hovered() || resp.dragged() {
                        7.0
                    } else {
                        5.5
                    },
                    FG,
                );
                if let Some(pos) = resp.interact_pointer_pos() {
                    if resp.dragged() || resp.clicked() || resp.drag_started() {
                        let f = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0);
                        self.seek_drag = Some((f * (count - 1) as f32).round() as u64);
                    }
                }
                if resp.drag_stopped() || resp.clicked() {
                    if let Some(i) = self.seek_drag.take() {
                        m.seek(i);
                    }
                }
                ui.label(
                    RichText::new(format!(
                        "{} / {}",
                        fmt_time(shown, m.fps),
                        fmt_time(m.count, m.fps)
                    ))
                    .monospace()
                    .color(MUTED),
                );
            }
            Input::None => {
                ui.label(RichText::new("No source").color(MUTED));
            }
        }
        if rec {
            ui.label(RichText::new("REC").color(ERROR).family(heading_family()));
        }
    }

    fn stage(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let rect = ui.max_rect();
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let ppp = ctx.pixels_per_point();
        let raw = self.raw_shown.as_ref().map(|r| (r.width, r.height));
        let scene = layout::compose(
            self.frame.as_deref(),
            &Params {
                view: self.view,
                fit: self.fit,
                fullscreen: self.fullscreen,
                split: self.split,
                vw: (rect.width() * ppp).round(),
                vh: (rect.height() * ppp).round(),
                gap: (6.0 * ppp).round(),
                raw,
                aspect: ASPECTS
                    .iter()
                    .position(|a| *a == self.settings.aspect)
                    .unwrap_or(0),
            },
        );
        let painter = ui.painter_at(rect);
        let to_pt = |x: f32, y: f32| pos2(rect.min.x + x / ppp, rect.min.y + y / ppp);
        let to_rect = |r: R| Rect::from_min_size(to_pt(r.x, r.y), vec2(r.w / ppp, r.h / ppp));
        let to_px = |p: Pos2| ((p.x - rect.min.x) * ppp, (p.y - rect.min.y) * ppp);

        painter.add(eframe::egui_wgpu::Callback::new_paint_callback(
            rect,
            render::Callback {
                items: scene.items.clone(),
                rect,
                pending: self.pending.clone(),
            },
        ));

        if scene.items.is_empty() {
            self.empty_state(ui, rect);
        }
        self.interact(&ctx, &resp, &scene, &to_px);

        for (i, (x, y, t)) in scene.labels.iter().enumerate() {
            let right = self.view == View::Split && i == 1;
            let g = painter.layout_no_wrap(t.to_string(), FontId::proportional(12.5), FG);
            let size = g.size() + vec2(12.0, 6.0);
            let base = to_pt(*x, *y);
            let min = if right {
                base + vec2(-10.0 - size.x, 10.0)
            } else {
                base + vec2(10.0, 10.0)
            };
            painter.rect_filled(
                Rect::from_min_size(min, size),
                4,
                SURFACE.gamma_multiply(0.92),
            );
            painter.galley(min + vec2(6.0, 3.0), g, FG);
        }
        if let (Some(x), Some(p)) = (scene.split_x, scene.panels.first()) {
            let a = to_pt(x, p.y);
            let b = to_pt(x, p.y + p.h);
            painter.line_segment([a, b], Stroke::new(2.0, WARN));
            painter.circle_filled(a.lerp(b, 0.5), 6.0, WARN);
        }
        if !self.fullscreen {
            if let Some(r) = self.draft.region {
                let c = if self.draft.region_on {
                    WARN
                } else {
                    Color32::from_gray(130)
                };
                for p in &scene.panels {
                    let (x0, y0) = layout::grid_to_screen(r[0], r[1], *p);
                    let (x1, y1) = layout::grid_to_screen(r[2], r[3], *p);
                    painter.rect_stroke(
                        Rect::from_min_max(to_pt(x0, y0), to_pt(x1, y1)),
                        0,
                        Stroke::new(2.0, c),
                        StrokeKind::Inside,
                    );
                }
            }
        }
        if let (Some((p, start)), Some(cur)) = (self.drag, ctx.input(|i| i.pointer.latest_pos())) {
            let pr = to_rect(p);
            painter.rect_stroke(
                Rect::from_two_pos(start, pr.clamp(cur)),
                0,
                Stroke::new(2.0, ACCENT_LIGHT),
                StrokeKind::Inside,
            );
        }
        if let (Some(d), Some(raw)) = (scene.raw, &self.raw_shown)
            && self.view == View::CaptureCrop
        {
            let dr = to_rect(d);
            let (kx, ky) = (
                dr.width() / raw.width as f32,
                dr.height() / raw.height as f32,
            );
            let [x0, x1, y0, y1] = self.crop.map(|v| v as f32);
            let line = (y1 - y0) / 224.0;
            let at = |x: f32, y: f32| dr.min + vec2(x * kx, y * ky);
            painter.rect_stroke(
                Rect::from_min_max(at(x0, y0 - 8.0 * line), at(x1, y1 + 8.0 * line)),
                0,
                Stroke::new(1.0, GRID_BLUE),
                StrokeKind::Inside,
            );
            painter.rect_stroke(
                Rect::from_min_max(at(x0, y0), at(x1, y1)),
                0,
                Stroke::new(2.0, WARN),
                StrokeKind::Inside,
            );
            tag(
                &painter,
                dr.min + vec2(10.0, 10.0),
                "Capture   yellow: active 256x224 area   blue: 240-line grid",
                FG,
            );
        }
        if self.overlay && (self.frame.is_some() || self.view == View::Original) {
            let lines: Vec<String> = self
                .stats_lines()
                .into_iter()
                .map(|(k, v)| format!("{k:<14}{v}"))
                .collect();
            let g = painter.layout_no_wrap(lines.join("\n"), FontId::monospace(12.0), FG);
            let size = g.size() + vec2(20.0, 16.0);
            let min = pos2(rect.max.x - size.x - 12.0, rect.max.y - size.y - 12.0);
            painter.rect_filled(
                Rect::from_min_size(min, size),
                6,
                SURFACE.gamma_multiply(0.94),
            );
            painter.galley(min + vec2(10.0, 8.0), g, FG);
        }
        if !self.status.is_empty() && !scene.items.is_empty() {
            tag(
                &painter,
                pos2(rect.min.x + 12.0, rect.max.y - 36.0),
                &self.status,
                if self.dead { ERROR } else { FG },
            );
        }
        if let Some((t, e, _)) = &self.notice {
            let g = painter.layout(
                t.clone(),
                FontId::proportional(13.5),
                if *e { ERROR } else { FG },
                (rect.width() - 80.0).max(200.0),
            );
            let size = g.size() + vec2(24.0, 14.0);
            let min = pos2(rect.center().x - size.x / 2.0, rect.min.y + 14.0);
            let r = Rect::from_min_size(min, size);
            painter.rect_filled(r, 6, SURFACE);
            painter.rect_stroke(
                r,
                6,
                Stroke::new(1.0, if *e { ERROR } else { BORDER }),
                StrokeKind::Inside,
            );
            painter.galley(min + vec2(12.0, 7.0), g, FG);
        }
        if self.fullscreen {
            if ctx.input(|i| i.pointer.delta() != Vec2::ZERO) {
                self.hint_until = Some(Instant::now() + Duration::from_secs(2));
            }
            match self.hint_until {
                Some(t)
                    if Instant::now() < t && !self.args.bench && self.args.screenshot.is_none() =>
                {
                    let what = if self.settings.output == "native" {
                        format!("Native {}", self.settings.aspect)
                    } else {
                        format!("{} {}", self.settings.output, self.settings.aspect)
                    };
                    let g = painter.layout_no_wrap(
                        format!("{what}    Space: pause    Esc: exit"),
                        FontId::proportional(13.5),
                        FG,
                    );
                    let size = g.size() + vec2(24.0, 14.0);
                    let min = pos2(rect.center().x - size.x / 2.0, rect.max.y - size.y - 24.0);
                    painter.rect_filled(Rect::from_min_size(min, size), 6, SURFACE);
                    painter.galley(min + vec2(12.0, 7.0), g, FG);
                    ctx.request_repaint_after(t - Instant::now());
                }
                _ => ctx.set_cursor_icon(egui::CursorIcon::None),
            }
        }
    }

    fn empty_state(&mut self, ui: &mut Ui, rect: Rect) {
        let busy = !matches!(self.input, Input::None);
        let text = if !self.status.is_empty() && (busy || self.dead) {
            self.status.clone()
        } else if busy {
            "Waiting for the first frame...".to_string()
        } else {
            "Start a capture or open a video".to_string()
        };
        let area = Rect::from_center_size(rect.center(), vec2(420.0, 120.0));
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(area)
                .layout(Layout::top_down(Align::Center)),
        );
        child.label(
            RichText::new(text)
                .family(heading_family())
                .size(18.0)
                .color(if self.dead { ERROR } else { FG }),
        );
        if !busy {
            child.add_space(4.0);
            child.label(RichText::new("You can also drop a video file here.").color(MUTED));
            child.add_space(10.0);
            child.horizontal(|ui| {
                ui.add_space(50.0);
                if ui.add(primary("Start capture")).clicked() {
                    self.start_capture();
                }
                if ui.button("Open video").clicked() {
                    self.dialog("video");
                }
                if ui.button("Simulate").clicked() {
                    self.dialog("simulate");
                }
            });
        }
    }

    fn interact(
        &mut self,
        ctx: &egui::Context,
        resp: &egui::Response,
        scene: &Scene,
        to_px: &dyn Fn(Pos2) -> (f32, f32),
    ) {
        if resp.double_clicked() && !self.selecting && self.frame.is_some() {
            self.set_fullscreen(ctx, !self.fullscreen);
            return;
        }
        if self.fullscreen {
            return;
        }
        let hit = |p: Pos2| {
            let (x, y) = to_px(p);
            scene
                .panels
                .iter()
                .position(|r| r.contains(x, y))
                .map(|i| (i, scene.panels[i]))
        };
        if let Some(h) = resp.hover_pos() {
            if let Some((i, _)) = hit(h) {
                if self.selecting
                    || (i == 0 && matches!(self.view, View::SideBySide | View::Difference))
                {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                } else if self.view == View::Split {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
            }
        }
        if resp.drag_started() {
            if let Some(o) = ctx.input(|i| i.pointer.press_origin()) {
                if let Some((i, p)) = hit(o) {
                    if self.selecting
                        || (i == 0 && matches!(self.view, View::SideBySide | View::Difference))
                    {
                        self.drag = Some((p, o));
                    }
                }
            }
        }
        if self.drag.is_none()
            && self.view == View::Split
            && !self.selecting
            && (resp.dragged() || resp.clicked())
        {
            if let (Some(pos), Some(p)) = (resp.interact_pointer_pos(), scene.panels.first()) {
                let (x, _) = to_px(pos);
                self.split = ((x - p.x) / p.w).clamp(0.0, 1.0);
            }
        }
        if resp.drag_stopped() {
            if let Some((p, start)) = self.drag.take() {
                self.selecting = false;
                if let Some(end) = ctx.input(|i| i.pointer.latest_pos()) {
                    let (a, b) = (to_px(start), to_px(end));
                    if let Some(r) = layout::normalize_region(
                        layout::screen_to_grid(a.0, a.1, p),
                        layout::screen_to_grid(b.0, b.1, p),
                    ) {
                        self.draft.region = Some(r);
                        self.drawer = true;
                        self.tab = Tab::Image;
                    }
                }
            }
        }
    }

    fn settings_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.heading("Settings");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.drawer = false;
                }
            });
        });
        ui.add_space(6.0);
        ui.columns(3, |c| {
            for (i, (t, l)) in [
                (Tab::Image, "Image"),
                (Tab::Source, "Source"),
                (Tab::Tools, "Tools"),
            ]
            .into_iter()
            .enumerate()
            {
                let b = if self.tab == t {
                    primary(l)
                } else {
                    egui::Button::new(l)
                };
                if wide(&mut c[i], b).clicked() {
                    self.tab = t;
                }
            }
        });
        ui.add_space(6.0);
        let dirty = self.draft != self.applied();
        ui.columns(2, |c| {
            let apply = if dirty {
                primary("Apply")
            } else {
                egui::Button::new("Apply")
            };
            if wide(&mut c[0], apply)
                .on_hover_text("Send every setting to the engine and save them")
                .clicked()
            {
                self.apply_draft();
            }
            c[1].add_enabled_ui(dirty, |ui| {
                if wide(ui, egui::Button::new("Revert"))
                    .on_hover_text("Discard the changes that were not applied")
                    .clicked()
                {
                    self.revert_draft();
                }
            });
        });
        if dirty {
            ui.label(
                RichText::new("Unapplied changes. Press Apply to use them.")
                    .color(WARN)
                    .size(13.0),
            );
        } else {
            muted(ui, "Changes take effect when you press Apply.");
        }
        ui.add_space(6.0);
        egui::ScrollArea::vertical()
            .id_salt(self.tab as u8)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(ui.available_width() - 6.0);
                match self.tab {
                    Tab::Image => self.tab_image(ui),
                    Tab::Source => self.tab_source(ui),
                    Tab::Tools => self.tab_tools(ui),
                }
            });
    }

    fn tab_image(&mut self, ui: &mut Ui) {
        section(ui, "Output");
        let outs: Vec<(&str, &str)> = OUTPUTS.iter().map(|o| (*o, output_label(o))).collect();
        choice(ui, "Resolution", &mut self.draft.settings.output, &outs);
        choice(
            ui,
            "Aspect",
            &mut self.draft.settings.aspect,
            &ASPECTS.map(|a| (a, a)),
        );
        choice(
            ui,
            "Filter",
            &mut self.draft.settings.filter,
            &[(FILTERS[0], "Nearest"), (FILTERS[1], "Sharp bilinear")],
        );
        row(ui, "Placement", |ui| {
            egui::ComboBox::from_id_salt("fit")
                .selected_text(self.draft.fit.label())
                .width(FIELD_W)
                .show_ui(ui, |ui| {
                    for f in Fit::ALL {
                        ui.selectable_value(&mut self.draft.fit, f, f.label());
                    }
                });
        });
        match layout::output_geometry(&self.draft.settings.output, &self.draft.settings.aspect) {
            Some(g) => muted(
                ui,
                format!(
                    "{}x{} canvas, picture {}x{} ({}x).",
                    g.cw, g.ch, g.w, g.h, g.scale
                ),
            ),
            None => muted(
                ui,
                "Native picture fitted to the window with the chosen aspect and filter.",
            ),
        }
        divider(ui);
        section(ui, "Restoration");
        self.model_choice(ui, "model_image");
        choice(
            ui,
            "Pipeline",
            &mut self.draft.settings.pipeline,
            &[("plain", "Plain"), ("palette", "Palette")],
        );
        let pal = self.draft.settings.pipeline == "palette";
        ui.add_enabled_ui(pal, |ui| {
            choice(
                ui,
                "Scene mode",
                &mut self.draft.settings.scene_mode,
                &[("scene", "Scene"), ("window", "Window")],
            );
            ui.add_enabled_ui(self.draft.settings.scene_mode == "window", |ui| {
                row(ui, "Window", |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.draft.settings.window)
                            .range(1..=64)
                            .suffix(" frames"),
                    )
                });
            });
        });
        choice(
            ui,
            "Level grid",
            &mut self.draft.settings.grid,
            &[("round", "Round"), ("bits", "Bits"), ("auto", "Auto")],
        );
        ui.checkbox(&mut self.draft.settings.temporal, "Temporal sum")
            .on_hover_text(
                "Combines aligned frames of a scene. Smooths still scenes but can ghost moving sprites. Off by default.",
            );
        ui.checkbox(&mut self.draft.settings.post_filter, "Post filter");
        ui.checkbox(
            &mut self.draft.resample,
            "Resample other video sizes to 512x240",
        );
        divider(ui);
        section(ui, "Region");
        muted(
            ui,
            "Press Select and drag over the picture, or drag on the input panel in Side by side.",
        );
        ui.checkbox(&mut self.draft.region_on, "Apply only inside the region");
        ui.horizontal(|ui| {
            let b = if self.selecting {
                primary("Cancel")
            } else {
                egui::Button::new("Select")
            };
            if ui.add_enabled(self.frame.is_some(), b).clicked() {
                self.selecting = !self.selecting;
                if self.selecting && matches!(self.view, View::CaptureCrop | View::Original) {
                    self.view = View::Output;
                }
            }
            if ui
                .add_enabled(self.draft.region.is_some(), egui::Button::new("Clear"))
                .clicked()
            {
                self.draft.region = None;
            }
        });
        match self.draft.region {
            Some(r) => {
                let (x0, x1) = ((r[0] * 256.0) as i32, (r[2] * 256.0).ceil() as i32);
                let (y0, y1) = ((r[1] * 240.0) as i32, (r[3] * 240.0).round() as i32);
                muted(
                    ui,
                    format!("{}x{} native pixels at ({x0}, {y0})", x1 - x0, y1 - y0),
                );
            }
            None => muted(ui, "Whole frame"),
        }
    }

    fn tab_source(&mut self, ui: &mut Ui) {
        section(ui, "Capture device");
        let label = |d: &Device| {
            if d.modes.is_empty() {
                d.name.clone()
            } else {
                format!("{} - {}", d.path, d.name)
            }
        };
        let cur = self
            .captures
            .get(self.cap_idx)
            .map(label)
            .unwrap_or_else(|| "No capture device found".into());
        let before = self.cap_idx;
        egui::ComboBox::from_id_salt("capture")
            .selected_text(cur)
            .width(ui.available_width())
            .truncate()
            .show_ui(ui, |ui| {
                for (i, d) in self.captures.iter().enumerate() {
                    ui.selectable_value(&mut self.cap_idx, i, label(d));
                }
            });
        if before != self.cap_idx {
            self.pick_mode();
        }
        if let Some(d) = self.captures.get(self.cap_idx) {
            if !d.modes.is_empty() {
                let modes = &d.modes;
                let mode = &mut self.cap_mode;
                row(ui, "Mode", |ui| {
                    egui::ComboBox::from_id_salt("mode")
                        .selected_text(mode.clone())
                        .width(FIELD_W)
                        .height(320.0)
                        .show_ui(ui, |ui| {
                            for m in modes {
                                let l = m.label();
                                ui.selectable_value(mode, l.clone(), l);
                            }
                        });
                });
            }
            if let Some(w) = &d.warning {
                ui.label(RichText::new(w).color(WARN).size(13.0));
            }
        }
        ui.horizontal(|ui| {
            if matches!(self.input, Input::Live(_)) {
                if ui.add(primary("Stop capture")).clicked() {
                    self.stop_input();
                }
                if ui.button("Restart").clicked() {
                    self.start_capture();
                }
            } else if ui
                .add_enabled(!self.captures.is_empty(), primary("Start capture"))
                .clicked()
            {
                self.start_capture();
            }
            if ui.button("Refresh").clicked() {
                let sel = self.captures.get(self.cap_idx).map(|d| d.path.clone());
                self.refresh_captures(sel.as_deref());
            }
        });
        if wide(ui, egui::Button::new("Simulate from file...")).clicked() {
            self.dialog("simulate");
        }
        divider(ui);
        section(ui, "Active area crop");
        egui::Grid::new("crop")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                for pair in [[0usize, 1], [2, 3]] {
                    for i in pair {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(["Left", "Right", "Top", "Bottom"][i])
                                    .color(MUTED)
                                    .size(13.0),
                            );
                            ui.add_sized(
                                [140.0, 28.0],
                                egui::DragValue::new(&mut self.draft.crop[i])
                                    .speed(0.5)
                                    .range(-400.0..=4000.0)
                                    .fixed_decimals(2),
                            );
                        });
                    }
                    ui.end_row();
                }
            });
        let (ax, ay) = crop::geometry(&self.draft.crop);
        muted(
            ui,
            format!("One native pixel = {ax:.3} x {ay:.3} capture pixels"),
        );
        let (w, h) = match &self.input {
            Input::Live(s) => (s.mode.width, s.mode.height),
            _ => (1280, 720),
        };
        ui.horizontal(|ui| {
            if ui.button("Calibrated default").clicked() {
                self.draft.crop = crop::default_crop(w, h);
            }
            if ui
                .button("Working grid")
                .on_hover_text("Use the whole frame as the 512x240 working grid")
                .clicked()
            {
                self.draft.crop = crop::grid_crop(w, h);
            }
        });
        if matches!(self.input, Input::Live(_)) && ui.button("Show crop on capture").clicked() {
            self.view = View::CaptureCrop;
        }
        divider(ui);
        section(ui, "Playback");
        let media = matches!(self.input, Input::Media(_));
        ui.add_enabled_ui(media, |ui| {
            row(ui, "Speed", |ui| {
                egui::ComboBox::from_id_salt("speed")
                    .selected_text(format!("{}x", self.draft.speed))
                    .width(FIELD_W)
                    .show_ui(ui, |ui| {
                        for s in [0.25, 0.5, 1.0, 2.0, 4.0] {
                            ui.selectable_value(&mut self.draft.speed, s, format!("{s}x"));
                        }
                    });
            });
            ui.checkbox(&mut self.draft.looping, "Loop video");
            ui.horizontal(|ui| {
                if ui.button("Previous frame").clicked() {
                    self.step(-1);
                }
                if ui.button("Next frame").clicked() {
                    self.step(1);
                }
            });
        });
        if !media {
            muted(ui, "Available when a video file or folder is open.");
        }
    }

    fn apply_crop(&mut self, c: Crop) {
        self.crop = c;
        if let Input::Live(s) = &self.input {
            s.set_crop(c);
        }
    }

    fn model_choice(&mut self, ui: &mut Ui, id: &str) {
        let mut w = self.draft.settings.weights.clone().unwrap_or_default();
        let shown = if w.is_empty() {
            "Loading...".into()
        } else {
            model_label(Path::new(&w))
        };
        row(ui, "Model", |ui| {
            egui::ComboBox::from_id_salt(id)
                .selected_text(shown)
                .width(FIELD_W)
                .truncate()
                .show_ui(ui, |ui| {
                    for p in &self.weights {
                        ui.selectable_value(&mut w, p.display().to_string(), model_label(p));
                    }
                });
        });
        if !w.is_empty() && self.draft.settings.weights.as_deref() != Some(&w) {
            self.draft.settings.weights = Some(w);
        }
    }

    fn tab_tools(&mut self, ui: &mut Ui) {
        section(ui, "Model");
        let kind = &mut self.draft.engine;
        row(ui, "Engine", |ui| {
            egui::ComboBox::from_id_salt("engine")
                .selected_text(kind.label())
                .width(FIELD_W)
                .truncate()
                .show_ui(ui, |ui| {
                    for k in [EngineKind::Rust, EngineKind::Python] {
                        ui.selectable_value(kind, k, k.label());
                    }
                });
        });
        let mut dev = self.draft.settings.device.clone().unwrap_or_default();
        let shown = self
            .devices
            .iter()
            .find(|d| d.0 == dev)
            .map(|d| d.1.clone())
            .unwrap_or_else(|| "Loading...".into());
        row(ui, "Device", |ui| {
            egui::ComboBox::from_id_salt("device")
                .selected_text(shown)
                .width(FIELD_W)
                .truncate()
                .show_ui(ui, |ui| {
                    for (id, l) in &self.devices {
                        ui.selectable_value(&mut dev, id.clone(), l);
                    }
                });
        });
        if !dev.is_empty() && self.draft.settings.device.as_deref() != Some(&dev) {
            self.draft.settings.device = Some(dev);
        }
        self.model_choice(ui, "model_tools");
        if wide(ui, egui::Button::new("Load other weights...")).clicked() {
            self.dialog("weights");
        }
        divider(ui);
        section(ui, "Save");
        if wide(ui, egui::Button::new("Snapshot"))
            .on_hover_text("Save the current frame (Ctrl+S)")
            .clicked()
        {
            self.snapshot();
        }
        let rec = self.recorder.as_ref().map(|_| self.rec_side);
        let b = if rec == Some(false) {
            primary("Stop recording output")
        } else {
            egui::Button::new("Record output")
        };
        if wide(ui, b).clicked() {
            self.toggle_recording(false);
        }
        let b = if rec == Some(true) {
            primary("Stop recording side by side")
        } else {
            egui::Button::new("Record side by side")
        };
        if wide(ui, b).clicked() {
            self.toggle_recording(true);
        }
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = self.out_dir.display().to_string();
        let dir = if !home.is_empty() && dir.starts_with(&home) {
            format!("~{}", &dir[home.len()..])
        } else {
            dir
        };
        muted(ui, format!("Saved to {dir}"));
        divider(ui);
        section(ui, "Performance");
        ui.checkbox(
            &mut self.draft.overlay,
            "Show statistics over the picture (I)",
        );
        egui::Grid::new("stats")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                for (k, v) in self.stats_lines() {
                    ui.label(RichText::new(k).color(MUTED).size(13.0));
                    ui.label(RichText::new(v).monospace());
                    ui.end_row();
                }
            });
        muted(ui, format!("Renderer: {}", self.adapter));
        if ui.button("Reset statistics").clicked() {
            self.stats = Stats {
                frames: self.stats.frames,
                ..Default::default()
            };
        }
        divider(ui);
        section(ui, "Shortcuts");
        egui::Grid::new("keys")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                for (k, v) in [
                    ("Space", "play or pause"),
                    ("Left / Right", "previous or next frame"),
                    ("F, F11", "fullscreen"),
                    ("Double click", "fullscreen"),
                    ("Esc", "leave fullscreen or close"),
                    ("V", "next view"),
                    ("O", "Original (raw source) on or off"),
                    ("S", "settings"),
                    ("I", "statistics overlay"),
                    ("Ctrl+O", "open video"),
                    ("Ctrl+S", "snapshot"),
                ] {
                    ui.label(RichText::new(k).monospace());
                    ui.label(RichText::new(v).color(MUTED).size(13.0));
                    ui.end_row();
                }
            });
    }
}

fn tag(p: &egui::Painter, min: Pos2, text: &str, color: Color32) {
    let g = p.layout_no_wrap(text.to_string(), FontId::proportional(12.5), color);
    p.rect_filled(
        Rect::from_min_size(min, g.size() + vec2(12.0, 6.0)),
        4,
        SURFACE.gamma_multiply(0.92),
    );
    p.galley(min + vec2(6.0, 3.0), g, color);
}
