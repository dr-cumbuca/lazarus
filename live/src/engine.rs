//! In-process restoration engine: the Lazarus network and the aligned logit sum run in ONNX Runtime.

use crate::pipeline::{self as P, Histogram, LOGITS, PLANE};
use crate::worker::Settings;
use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{IoBinding, Session};
use ort::value::Tensor;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

const TEMPORAL: &[u8] = include_bytes!("../graphs/temporal.onnx");
const PALETTE: &[u8] = include_bytes!("../graphs/palette.onnx");
const COPY: &[u8] = include_bytes!("../graphs/copy.onnx");

const LOGIT_SHAPE: [usize; 5] = [1, 3, 32, 240, 256];
const LUMA_SHAPE: [usize; 4] = [1, 1, 240, 256];
const LEVEL_SHAPE: [usize; 4] = [1, 3, 240, 256];

fn oe<R>(e: ort::Error<R>) -> anyhow::Error {
    anyhow!("ONNX Runtime: {}", e.message())
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
}

/// Location of libonnxruntime.so: ORT_DYLIB_PATH, next to the binary, or ~/.local/lib/lazarus-live/onnxruntime.
pub fn find_runtime() -> Result<PathBuf> {
    let mut cands = Vec::new();
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        cands.push(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        cands.push(dir.join("onnxruntime/lib/libonnxruntime.so"));
        cands.push(dir.join("libonnxruntime.so"));
    }
    cands.push(home().join(".local/lib/lazarus-live/onnxruntime/lib/libonnxruntime.so"));
    cands.into_iter().find(|p| p.is_file()).ok_or_else(|| {
        anyhow!("ONNX Runtime not found; run live/install_onnxruntime.sh or set ORT_DYLIB_PATH")
    })
}

fn preload_cuda(runtime: &Path) {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(v) = std::env::var_os("LAZARUS_CUDA_LIBS") {
        dirs.extend(std::env::split_paths(&v));
    }
    if let Some(d) = runtime.parent() {
        dirs.push(d.join("cuda"));
        dirs.push(d.to_path_buf());
    }
    let libs = ort::ep::cuda::CUDA_DYLIBS
        .iter()
        .chain(ort::ep::cuda::CUDNN_DYLIBS);
    for lib in libs {
        if let Some(p) = dirs.iter().map(|d| d.join(lib)).find(|p| p.exists()) {
            let _ = ort::util::preload_dylib(&p);
        }
    }
}

pub fn environment() -> Result<&'static Environment> {
    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let rt = find_runtime().map_err(|e| e.to_string())?;
        preload_cuda(&rt);
        let env = ort::init_from(&rt)
            .map_err(|e| format!("cannot load {}: {e}", rt.display()))?
            .with_name("lazarus-live")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())?;
        env.set_log_level(ort::logging::LogLevel::Error);
        Ok(env)
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Cuda(i32),
    Cpu,
}

impl Device {
    pub fn parse(s: &str) -> Result<Self> {
        if s == "cpu" {
            return Ok(Device::Cpu);
        }
        if s == "cuda" {
            return Ok(Device::Cuda(0));
        }
        if let Some(i) = s.strip_prefix("cuda:") {
            return Ok(Device::Cuda(i.parse().context("invalid CUDA device")?));
        }
        bail!("unknown device {s}")
    }
    pub fn id(&self) -> String {
        match self {
            Device::Cuda(i) => format!("cuda:{i}"),
            Device::Cpu => "cpu".into(),
        }
    }
}

enum Model<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
}

fn session(dev: Device, m: Model) -> Result<Session> {
    let env = environment()?;
    let mut b = Session::builder(env)
        .map_err(oe)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(oe)?
        .with_log_level(ort::logging::LogLevel::Error)
        .map_err(oe)?;
    if let Device::Cuda(i) = dev {
        let tf32 = std::env::var("LAZARUS_TF32").is_ok_and(|v| v == "1");
        b = b
            .with_intra_threads(1)
            .map_err(oe)?
            .with_execution_providers([ort::ep::CUDA::default()
                .with_device_id(i)
                .with_tf32(tf32)
                .build()
                .error_on_failure()])
            .map_err(oe)?;
    }
    match m {
        Model::File(p) => b.commit_from_file(p),
        Model::Bytes(x) => b.commit_from_memory(x),
    }
    .map_err(oe)
}

/// Resolves the ONNX model for a weights path, exporting a .pt file with Python when needed.
pub fn resolve_model(
    repo: &Path,
    python: &str,
    weights: Option<&str>,
) -> Result<(PathBuf, PathBuf)> {
    let w = weights
        .filter(|w| !w.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("weights/lazarus_v1.0.pt"));
    if w.extension().is_some_and(|e| e == "onnx") {
        if !w.is_file() {
            bail!("{} not found", w.display());
        }
        return Ok((w.clone(), w));
    }
    let beside = w.with_extension("onnx");
    if beside.is_file() {
        return Ok((w, beside));
    }
    if !w.is_file() {
        bail!("{} not found", w.display());
    }
    let meta = std::fs::metadata(&w)?;
    let stamp = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let stem = w.file_stem().unwrap_or_default().to_string_lossy();
    let cache = home()
        .join(".cache/lazarus/onnx")
        .join(format!("{stem}-{}-{stamp}.onnx", meta.len()));
    if !cache.is_file() {
        std::fs::create_dir_all(cache.parent().unwrap())?;
        let tmp = cache.with_extension("tmp.onnx");
        let out = std::process::Command::new(python)
            .args(["-W", "ignore", "-m", "lazarus.export_onnx", "--weights"])
            .arg(&w)
            .arg("--output")
            .arg(&tmp)
            .current_dir(repo)
            .env("PYTHONPATH", repo)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .with_context(|| format!("cannot start {python} to export {}", w.display()))?;
        if !out.status.success() {
            bail!(
                "ONNX export failed: {}",
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .last()
                    .unwrap_or("")
            );
        }
        std::fs::rename(&tmp, &cache)?;
    }
    Ok((w, cache))
}

/// Network, aligned logit sum and palette snap on one device.
pub struct Backend {
    pub device: Device,
    net: Session,
    temporal: Session,
    palette: Session,
    copy: Option<Session>,
    frame: Tensor<u8>,
    logits: Tensor<f32>,
    luma: [Tensor<f32>; 2],
    acc: [Tensor<f32>; 2],
    keep: Tensor<f32>,
    levels: Tensor<u8>,
    pal: Tensor<i64>,
    mask: Tensor<f32>,
    snapped: Tensor<u8>,
    cur: usize,
    fresh: bool,
    net_b: [IoBinding; 2],
    tmp_b: [IoBinding; 2],
    pal_b: [IoBinding; 2],
    cpu_post: Option<CpuPost>,
}

struct CpuPost {
    acc: Vec<f32>,
    prev: Vec<f32>,
    levels: Vec<u8>,
}

impl Backend {
    pub fn new(model: &Path, device: Device) -> Result<Self> {
        let net = session(device, Model::File(model))?;
        let temporal = session(device, Model::Bytes(TEMPORAL))?;
        let palette = session(device, Model::Bytes(PALETTE))?;
        let (dev_alloc, host_alloc) = match device {
            Device::Cuda(i) => (
                Allocator::new(
                    &net,
                    MemoryInfo::new(
                        AllocationDevice::CUDA,
                        i,
                        AllocatorType::Device,
                        MemoryType::Default,
                    )
                    .map_err(oe)?,
                )
                .map_err(oe)?,
                Allocator::default(),
            ),
            Device::Cpu => (Allocator::default(), Allocator::default()),
        };
        let frame = Tensor::<u8>::new(&host_alloc, [1usize, 240, 512, 3]).map_err(oe)?;
        let mut logits = Tensor::<f32>::new(&dev_alloc, LOGIT_SHAPE).map_err(oe)?;
        let mut luma = [
            Tensor::<f32>::new(&dev_alloc, LUMA_SHAPE).map_err(oe)?,
            Tensor::<f32>::new(&dev_alloc, LUMA_SHAPE).map_err(oe)?,
        ];
        let mut acc = [
            Tensor::<f32>::new(&dev_alloc, LOGIT_SHAPE).map_err(oe)?,
            Tensor::<f32>::new(&dev_alloc, LOGIT_SHAPE).map_err(oe)?,
        ];
        let keep = Tensor::<f32>::new(&host_alloc, [1usize]).map_err(oe)?;
        let mut levels = Tensor::<u8>::new(&host_alloc, LEVEL_SHAPE).map_err(oe)?;
        let pal = Tensor::<i64>::new(&host_alloc, [P::PALETTE_SIZE, 3]).map_err(oe)?;
        let mask = Tensor::<f32>::new(&host_alloc, [P::PALETTE_SIZE]).map_err(oe)?;
        let mut snapped = Tensor::<u8>::new(&host_alloc, LEVEL_SHAPE).map_err(oe)?;

        let mut net_b = [
            net.create_binding().map_err(oe)?,
            net.create_binding().map_err(oe)?,
        ];
        let mut tmp_b = [
            temporal.create_binding().map_err(oe)?,
            temporal.create_binding().map_err(oe)?,
        ];
        let mut pal_b = [
            palette.create_binding().map_err(oe)?,
            palette.create_binding().map_err(oe)?,
        ];
        for i in 0..2 {
            net_b[i].bind_output("logits", &mut logits).map_err(oe)?;
            net_b[i].bind_output("luma", &mut luma[i]).map_err(oe)?;
            tmp_b[i].bind_input("logits", &logits).map_err(oe)?;
            tmp_b[i].bind_input("acc", &acc[1 - i]).map_err(oe)?;
            tmp_b[i].bind_input("luma", &luma[i]).map_err(oe)?;
            tmp_b[i].bind_input("prev_luma", &luma[1 - i]).map_err(oe)?;
            tmp_b[i].bind_output("total", &mut acc[i]).map_err(oe)?;
            tmp_b[i].bind_output("levels", &mut levels).map_err(oe)?;
            pal_b[i].bind_input("total", &acc[i]).map_err(oe)?;
            pal_b[i].bind_output("snapped", &mut snapped).map_err(oe)?;
        }
        let cpu_post = std::env::var("LAZARUS_CPU_POST")
            .is_ok_and(|v| v == "1")
            .then(|| CpuPost {
                acc: Vec::new(),
                prev: Vec::new(),
                levels: Vec::new(),
            });
        let mut b = Backend {
            device,
            net,
            temporal,
            palette,
            copy: None,
            frame,
            logits,
            luma,
            acc,
            keep,
            levels,
            pal,
            mask,
            snapped,
            cur: 0,
            fresh: true,
            net_b,
            tmp_b,
            pal_b,
            cpu_post,
        };
        // Warm up so the first live frame does not pay for kernel selection.
        let blank = vec![0u8; 240 * 512 * 3];
        b.step(&blank, true)?;
        b.step(&blank, false)?;
        b.snap(&[[0, 0, 0]])?;
        b.reset();
        Ok(b)
    }

    pub fn reset(&mut self) {
        self.fresh = true;
    }

    pub fn infer(&mut self, rgb: &[u8]) -> Result<()> {
        let i = 1 - self.cur;
        self.frame.extract_tensor_mut().1.copy_from_slice(rgb);
        self.net_b[i].bind_input("frame", &self.frame).map_err(oe)?;
        drop(self.net.run_binding(&self.net_b[i]).map_err(oe)?);
        self.net_b[i].synchronize_outputs().map_err(oe)?;
        Ok(())
    }

    /// Runs the network and one step of the aligned logit sum.
    pub fn step(&mut self, rgb: &[u8], cut: bool) -> Result<()> {
        self.infer(rgb)?;
        let i = 1 - self.cur;
        let fresh = cut || self.fresh;
        if self.cpu_post.is_some() {
            let lg = self.download_logits(i)?;
            let lu = self.download_luma(i)?;
            let c = self.cpu_post.as_mut().unwrap();
            c.acc = if fresh {
                lg
            } else {
                let m = P::estimate_motion(&lu, &c.prev);
                P::accumulate_cpu(&c.acc, &lg, &m)
            };
            c.prev = lu;
            c.levels = P::argmax_levels(&c.acc);
        } else {
            self.keep.extract_tensor_mut().1[0] = if fresh { 0.0 } else { 1.0 };
            self.tmp_b[i].bind_input("keep", &self.keep).map_err(oe)?;
            drop(self.temporal.run_binding(&self.tmp_b[i]).map_err(oe)?);
            self.tmp_b[i].synchronize_outputs().map_err(oe)?;
        }
        self.cur = i;
        self.fresh = false;
        Ok(())
    }

    pub fn levels(&self) -> &[u8] {
        match &self.cpu_post {
            Some(c) => &c.levels,
            None => self.levels.extract_tensor().1,
        }
    }

    pub fn snap(&mut self, palette: &[[u8; 3]]) -> Result<Vec<u8>> {
        if let Some(c) = &self.cpu_post {
            return Ok(P::snap_cpu(&c.acc, &c.levels, palette));
        }
        {
            let p = self.pal.extract_tensor_mut().1;
            let m = self.mask.extract_tensor_mut().1;
            for k in 0..P::PALETTE_SIZE {
                let e = palette.get(k);
                for c in 0..3 {
                    p[k * 3 + c] = e.map_or(0, |v| v[c] as i64);
                }
                m[k] = if e.is_some() { 0.0 } else { f32::NEG_INFINITY };
            }
        }
        let b = &mut self.pal_b[self.cur];
        b.bind_input("levels", &self.levels).map_err(oe)?;
        b.bind_input("palette", &self.pal).map_err(oe)?;
        b.bind_input("mask", &self.mask).map_err(oe)?;
        drop(
            self.palette
                .run_binding(&self.pal_b[self.cur])
                .map_err(oe)?,
        );
        self.pal_b[self.cur].synchronize_outputs().map_err(oe)?;
        Ok(self.snapped.extract_tensor().1.to_vec())
    }

    fn download(&mut self, which: u8, i: usize) -> Result<Vec<f32>> {
        if self.copy.is_none() {
            self.copy = Some(session(self.device, Model::Bytes(COPY))?);
        }
        let s = self.copy.as_mut().unwrap();
        let src = match which {
            0 => &self.logits,
            _ => &self.acc[i],
        };
        let out = s.run(ort::inputs!["total" => src]).map_err(oe)?;
        let v = out["host"]
            .try_extract_tensor::<f32>()
            .map_err(oe)?
            .1
            .to_vec();
        debug_assert_eq!(v.len(), LOGITS);
        Ok(v)
    }

    pub fn download_logits(&mut self, i: usize) -> Result<Vec<f32>> {
        self.download(0, i)
    }

    pub fn download_luma(&mut self, i: usize) -> Result<Vec<f32>> {
        let t = self.luma[i].to(AllocationDevice::CPU, 0).map_err(oe)?;
        Ok(t.extract_tensor().1.to_vec())
    }

    pub fn download_total(&mut self) -> Result<Vec<f32>> {
        if let Some(c) = &self.cpu_post {
            return Ok(c.acc.clone());
        }
        self.download(1, self.cur)
    }

    /// Snaps a stored sum (used by the offline scene mode).
    pub fn snap_stored(
        &mut self,
        total: &[f32],
        levels: &[u8],
        palette: &[[u8; 3]],
    ) -> Result<Vec<u8>> {
        if self.cpu_post.is_some() {
            return Ok(P::snap_cpu(total, levels, palette));
        }
        let t = Tensor::<f32>::from_array((LOGIT_SHAPE, total.to_vec())).map_err(oe)?;
        let l = Tensor::<u8>::from_array((LEVEL_SHAPE, levels.to_vec())).map_err(oe)?;
        let mut p = vec![0i64; P::PALETTE_SIZE * 3];
        let mut m = vec![f32::NEG_INFINITY; P::PALETTE_SIZE];
        for (k, e) in palette.iter().enumerate() {
            for c in 0..3 {
                p[k * 3 + c] = e[c] as i64;
            }
            m[k] = 0.0;
        }
        let p = Tensor::<i64>::from_array(([P::PALETTE_SIZE, 3], p)).map_err(oe)?;
        let m = Tensor::<f32>::from_array(([P::PALETTE_SIZE], m)).map_err(oe)?;
        let out = self
            .palette
            .run(ort::inputs!["total" => t, "levels" => l, "palette" => p, "mask" => m])
            .map_err(oe)?;
        Ok(out["snapped"]
            .try_extract_tensor::<u8>()
            .map_err(oe)?
            .1
            .to_vec())
    }

    pub fn current(&self) -> usize {
        self.cur
    }
}

/// Live stream state, the same behaviour as StreamEngine in lazarus/live_worker.py.
pub struct Engine {
    pub backend: Backend,
    pub settings: Settings,
    repo: PathBuf,
    python: String,
    prev: Option<Vec<u8>>,
    scene_hist: Option<Histogram>,
    window_hists: VecDeque<Histogram>,
    bits: Option<bool>,
    hist_done: bool,
}

pub fn cuda_devices() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(o) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index,name", "--format=csv,noheader"])
        .output()
    {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some((i, n)) = line.split_once(',') {
                let id = format!("cuda:{}", i.trim());
                out.push((id.clone(), format!("{id} - {}", n.trim())));
            }
        }
    }
    out
}

impl Engine {
    fn build(repo: &Path, python: &str, s: &Settings) -> Result<(Backend, Settings)> {
        let (w, model) = resolve_model(repo, python, s.weights.as_deref())?;
        let backend = match s.device.as_deref().filter(|d| !d.is_empty()) {
            Some(d) => Backend::new(&model, Device::parse(d)?)?,
            None => match Backend::new(&model, Device::Cuda(0)) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[lazarus-live] CUDA unavailable ({e}); using the CPU");
                    Backend::new(&model, Device::Cpu)?
                }
            },
        };
        let mut s = s.clone();
        s.weights = Some(w.display().to_string());
        s.device = Some(backend.device.id());
        Ok((backend, s))
    }

    pub fn new(repo: &Path, python: &str, s: &Settings) -> Result<Self> {
        let (backend, settings) = Self::build(repo, python, s)?;
        Ok(Engine {
            backend,
            settings,
            repo: repo.to_path_buf(),
            python: python.to_string(),
            prev: None,
            scene_hist: None,
            window_hists: VecDeque::new(),
            bits: None,
            hist_done: false,
        })
    }

    pub fn reset(&mut self) {
        self.backend.reset();
        self.prev = None;
        self.scene_hist = None;
        self.window_hists.clear();
        self.bits = None;
        self.hist_done = false;
    }

    pub fn configure(&mut self, s: &Settings) -> Result<bool> {
        let mut s = s.clone();
        if s.weights.as_deref().is_none_or(str::is_empty) {
            s.weights = self.settings.weights.clone();
        }
        if s.device.as_deref().is_none_or(str::is_empty) {
            s.device = self.settings.device.clone();
        }
        s.window = s.window.clamp(1, 64);
        let rebuilt = s.weights != self.settings.weights || s.device != self.settings.device;
        if rebuilt {
            let (b, ns) = Self::build(&self.repo, &self.python, &s)?;
            self.backend = b;
            s = ns;
            self.reset();
        }
        if s.grid != self.settings.grid {
            self.bits = None;
        }
        if s.pipeline != self.settings.pipeline && !rebuilt {
            self.scene_hist = None;
            self.window_hists.clear();
            self.hist_done = false;
        }
        let toggled = s.temporal != self.settings.temporal && !rebuilt;
        self.settings = s;
        if toggled && let Some(f) = self.prev.as_ref() {
            // Restart from the current frame so a paused picture updates and no stale sum carries over.
            self.backend.step(f, true)?;
            self.scene_hist = None;
            self.window_hists.clear();
            self.hist_done = false;
        }
        Ok(rebuilt)
    }

    pub fn push(&mut self, frame: Vec<u8>, pre_ms: f32) -> Result<(Vec<u8>, [f32; 4])> {
        let t0 = Instant::now();
        let cut = self
            .prev
            .as_ref()
            .is_none_or(|p| P::frame_difference(p, &frame) > P::CUT_THRESHOLD);
        if cut {
            self.scene_hist = None;
            self.window_hists.clear();
        }
        self.prev = Some(frame);
        let t1 = Instant::now();
        let fresh = cut || !self.settings.temporal;
        self.backend.step(self.prev.as_ref().unwrap(), fresh)?;
        let t2 = Instant::now();
        self.hist_done = false;
        let out = self.decode()?;
        let t3 = Instant::now();
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f32() * 1000.0;
        Ok((out, [ms(t1, t2), pre_ms + ms(t0, t1), ms(t2, t3), 0.0]))
    }

    pub fn last_input(&self) -> Option<&[u8]> {
        self.prev.as_deref()
    }

    pub fn decode(&mut self) -> Result<Vec<u8>> {
        let frame = self.prev.as_ref().context("no frame")?;
        let cfg = &self.settings;
        let bits = if cfg.grid == "auto" {
            *self.bits.get_or_insert_with(|| {
                let (b, r) = P::grid_coverage(frame);
                b > r
            })
        } else {
            cfg.grid == "bits"
        };
        let levels = if cfg.pipeline == "palette" {
            if !self.hist_done {
                let h = P::color_histogram(self.backend.levels());
                match self.scene_hist.as_mut() {
                    Some(s) => P::add_histogram(s, &h),
                    None => self.scene_hist = Some(h.clone()),
                }
                self.window_hists.push_back(h);
                if self.window_hists.len() > 256 {
                    self.window_hists.pop_front();
                }
                self.hist_done = true;
            }
            let pal = if cfg.scene_mode == "window" {
                let mut h = vec![0u32; 32768];
                for w in self.window_hists.iter().rev().take(cfg.window as usize) {
                    P::add_histogram(&mut h, w);
                }
                P::estimate_palette(&h, P::PALETTE_SIZE)
            } else {
                P::estimate_palette(self.scene_hist.as_ref().unwrap(), P::PALETTE_SIZE)
            };
            self.backend.snap(&pal)?
        } else {
            self.backend.levels().to_vec()
        };
        debug_assert_eq!(levels.len(), 3 * PLANE);
        let rgb = P::to_rgb(&levels, bits, cfg.post_filter);
        Ok(P::apply_region(frame, rgb, cfg.region))
    }
}

/// Offline restoration of a whole sequence, matching LazarusRestorer.restore_stream when temporal is on.
pub fn restore_sequence(
    b: &mut Backend,
    frames: &[u8],
    s: &Settings,
    cuts: Option<&[bool]>,
) -> Result<Vec<u8>> {
    const F: usize = 240 * 512 * 3;
    let n = frames.len() / F;
    let fr = |i: usize| &frames[i * F..(i + 1) * F];
    let bits = if s.grid == "auto" {
        let (mut cb, mut cr) = (0, 0);
        for i in (0..n).step_by((n / 32).max(1)) {
            let (x, y) = P::grid_coverage(fr(i));
            cb += x;
            cr += y;
        }
        cb > cr
    } else {
        s.grid == "bits"
    };
    let mut out = Vec::with_capacity(frames.len());
    let mut pending: Vec<(Vec<f32>, Vec<u8>)> = Vec::new();
    let mut window: VecDeque<Histogram> = VecDeque::new();
    let flush = |b: &mut Backend,
                 pending: &mut Vec<(Vec<f32>, Vec<u8>)>,
                 out: &mut Vec<u8>|
     -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let mut h = vec![0u32; 32768];
        for (_, l) in pending.iter() {
            P::add_histogram(&mut h, &P::color_histogram(l));
        }
        let pal = P::estimate_palette(&h, P::PALETTE_SIZE);
        for (t, l) in pending.drain(..) {
            let lv = b.snap_stored(&t, &l, &pal)?;
            out.extend(P::to_rgb(&lv, bits, s.post_filter));
        }
        Ok(())
    };
    b.reset();
    for i in 0..n {
        let cut = i == 0
            || match cuts {
                Some(c) => c[i],
                None => P::frame_difference(fr(i - 1), fr(i)) > P::CUT_THRESHOLD,
            };
        b.step(fr(i), cut || !s.temporal)?;
        if s.pipeline == "plain" {
            out.extend(P::to_rgb(b.levels(), bits, s.post_filter));
        } else if s.scene_mode == "scene" {
            if cut {
                flush(b, &mut pending, &mut out)?;
            }
            pending.push((b.download_total()?, b.levels().to_vec()));
        } else {
            if cut {
                window.clear();
            }
            window.push_back(P::color_histogram(b.levels()));
            while window.len() > s.window as usize {
                window.pop_front();
            }
            let mut h = vec![0u32; 32768];
            for w in &window {
                P::add_histogram(&mut h, w);
            }
            let lv = b.snap(&P::estimate_palette(&h, P::PALETTE_SIZE))?;
            out.extend(P::to_rgb(&lv, bits, s.post_filter));
        }
    }
    flush(b, &mut pending, &mut out)?;
    Ok(out)
}
