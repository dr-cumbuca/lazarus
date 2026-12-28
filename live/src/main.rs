//! lazarus-live: GPU-accelerated viewer for Lazarus video restoration.

mod app;
mod config;
mod crop;
mod engine;
mod layout;
mod media;
mod offline;
mod pipeline;
mod render;
mod save;
mod scale;
mod shm;
mod source;
mod theme;
mod v4l2;
mod worker;

use clap::Parser;
use std::path::PathBuf;

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .to_lowercase()
        .split_once('x')
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .ok_or("expected WxH")?;
    Ok((
        w.parse().map_err(|_| "invalid width")?,
        h.parse().map_err(|_| "invalid height")?,
    ))
}

#[derive(Parser, Debug)]
#[command(
    name = "lazarus-live",
    version,
    about = "Live viewer for Lazarus video restoration"
)]
pub struct Args {
    /// Video file or folder of frames to play.
    pub path: Option<PathBuf>,
    /// Start a capture device (/dev/videoN, empty for the first one, or a video as a simulated device).
    #[arg(long, num_args = 0..=1, default_missing_value = "auto")]
    pub capture: Option<String>,
    /// Capture mode, e.g. "MJPG 1280x720@60".
    #[arg(long)]
    pub mode: Option<String>,
    /// Active 256x224 area in capture pixels: X0 X1 Y0 Y1.
    #[arg(long, num_args = 4, allow_negative_numbers = true)]
    pub crop: Option<Vec<f64>>,
    /// Treat the capture as already laid out like the 512x240 working grid.
    #[arg(long)]
    pub grid_input: bool,
    /// Resize a simulated capture source to WxH.
    #[arg(long, value_parser = parse_size)]
    pub simulate: Option<(u32, u32)>,
    /// Read a simulated capture source as fast as possible.
    #[arg(long)]
    pub no_pace: bool,
    /// List V4L2 capture devices and their modes.
    #[arg(long)]
    pub list_captures: bool,
    #[arg(long, default_value = "plain", value_parser = ["plain", "palette"])]
    pub pipeline: String,
    #[arg(long, default_value = "scene", value_parser = ["scene", "window"])]
    pub scene_mode: String,
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub window: u32,
    #[arg(long, default_value = "round", value_parser = ["round", "bits", "auto"])]
    pub grid: String,
    #[arg(long)]
    pub post_filter: bool,
    /// Sum logits across frames with motion alignment (off by default; can ghost moving sprites).
    #[arg(long)]
    pub temporal: bool,
    #[arg(long, default_value = "native", value_parser = worker::OUTPUTS)]
    pub output: String,
    #[arg(long, default_value = "4:3", value_parser = worker::ASPECTS)]
    pub aspect: String,
    #[arg(long, default_value = "sharp-bilinear", value_parser = worker::FILTERS)]
    pub filter: String,
    /// Weights file (default: weights/lazarus_v1.0.pt).
    #[arg(long)]
    pub weights: Option<PathBuf>,
    /// Compute device, e.g. cuda:0 or cpu.
    #[arg(long)]
    pub device: Option<String>,
    /// Normalized region 0..1 on the working grid: X0 Y0 X1 Y1.
    #[arg(long, num_args = 4)]
    pub region: Option<Vec<f32>>,
    #[arg(long, value_enum, default_value = "output")]
    pub view: layout::View,
    #[arg(long, value_enum, default_value = "auto")]
    pub fit: layout::Fit,
    #[arg(long)]
    pub fullscreen: bool,
    /// Start playing an opened video.
    #[arg(long)]
    pub autoplay: bool,
    /// Open the settings panel on this tab.
    #[arg(long, value_parser = ["image", "source", "tools"])]
    pub settings: Option<String>,
    /// Show the statistics overlay.
    #[arg(long)]
    pub stats: bool,
    /// Folder for snapshots and recordings (default ~/lazarus_output).
    #[arg(long)]
    pub snapshot_dir: Option<PathBuf>,
    /// Lazarus repository containing lazarus/live_worker.py (or LAZARUS_REPO).
    #[arg(long)]
    pub repo: Option<PathBuf>,
    /// Inference engine: the built-in Rust engine or the Python worker.
    #[arg(long, value_enum, default_value = "rust")]
    pub engine: worker::EngineKind,
    /// Start from the default settings and do not save them.
    #[arg(long)]
    pub no_config: bool,
    /// Python interpreter for the fallback worker and for exporting new weights (or LAZARUS_PYTHON).
    #[arg(long)]
    pub python: Option<String>,
    /// Window size WxH.
    #[arg(long, value_parser = parse_size, default_value = "1280x800")]
    pub size: (u32, u32),
    /// Save a screenshot of the window after --seconds and exit.
    #[arg(long)]
    pub screenshot: Option<PathBuf>,
    /// Measure performance for --seconds, print a JSON report and exit.
    #[arg(long)]
    pub bench: bool,
    #[arg(long, default_value_t = 8.0)]
    pub seconds: f64,
    /// Restore a raw file of 240x512 RGB frames offline with the Rust engine (needs --restore-out).
    #[arg(long, hide = true)]
    pub restore_raw: Option<PathBuf>,
    #[arg(long, hide = true)]
    pub restore_out: Option<PathBuf>,
    #[arg(long, hide = true)]
    pub restore_cuts: Option<PathBuf>,
    #[arg(long, hide = true)]
    pub restore_logits: bool,
    #[arg(long, hide = true)]
    pub restore_live: bool,
    /// Disable vsync (benchmarking).
    #[arg(long)]
    pub no_vsync: bool,
}

fn main() -> anyhow::Result<()> {
    use clap::{CommandFactory, FromArgMatches};
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches)?;
    if args.list_captures {
        use std::io::Write;
        let mut text = String::new();
        let devs = v4l2::list_devices();
        if devs.is_empty() {
            text.push_str("no V4L2 capture device (/dev/video*) found\n");
        }
        for d in devs {
            text += &format!(
                "{}: {} [{}]{}\n",
                d.path,
                d.name,
                d.bus,
                d.warning.map(|w| format!("  ({w})")).unwrap_or_default()
            );
            for m in d.modes {
                text += &format!("    {}\n", m.label());
            }
        }
        let _ = std::io::stdout().write_all(text.as_bytes());
        return Ok(());
    }
    let repo = worker::find_repo(args.repo.as_deref())?;
    let python = worker::find_python(args.python.as_deref());
    if args.restore_raw.is_some() {
        return offline::run(&args, &repo, &python);
    }
    let saved = if args.no_config || args.bench || args.screenshot.is_some() {
        args.no_config = true;
        config::Saved::default()
    } else {
        let mut saved = config::load();
        if config::migrate(&mut saved)
            && config::path().is_file()
            && let Err(e) = config::save(&saved)
        {
            eprintln!("[lazarus-live] cannot update saved settings: {e}");
        }
        config::apply(&mut args, &saved, &|id| {
            matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
        });
        saved
    };
    let mut wgpu_options = eframe::WgpuConfiguration::default();
    wgpu_options.surface = eframe::SurfaceConfig::LOW_LATENCY;
    if args.no_vsync {
        wgpu_options.surface.present_mode = eframe::wgpu::PresentMode::AutoNoVsync;
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Lazarus Live")
            .with_app_id("lazarus-live")
            .with_inner_size([args.size.0 as f32, args.size.1 as f32])
            .with_min_inner_size([860.0, 480.0])
            .with_fullscreen(args.fullscreen),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "Lazarus Live",
        options,
        Box::new(move |cc| Ok(Box::new(app::LiveApp::new(cc, args, repo, python, saved)?))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}
