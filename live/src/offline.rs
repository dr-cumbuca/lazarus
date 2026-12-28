//! Offline use of the Rust engine, for parity checks against the Python pipeline.

use crate::Args;
use crate::engine::{Backend, Device, Engine, resolve_model, restore_sequence};
use crate::worker::Settings;
use anyhow::{Context, Result};
use std::path::Path;
use std::time::Instant;

pub fn run(args: &Args, repo: &Path, python: &str) -> Result<()> {
    let input = std::fs::read(args.restore_raw.as_ref().unwrap())?;
    let out_path = args
        .restore_out
        .as_ref()
        .context("--restore-out is required")?;
    let s = Settings {
        pipeline: args.pipeline.clone(),
        scene_mode: args.scene_mode.clone(),
        window: args.window,
        grid: args.grid.clone(),
        post_filter: args.post_filter,
        temporal: args.temporal,
        weights: args.weights.as_ref().map(|p| p.display().to_string()),
        device: args.device.clone(),
        ..Default::default()
    };
    const F: usize = 240 * 512 * 3;
    let n = input.len() / F;
    let t;
    let out = if args.restore_live {
        let mut e = Engine::new(repo, python, &s)?;
        t = Instant::now();
        let mut out = Vec::with_capacity(input.len());
        for f in input.chunks_exact(F) {
            out.extend(e.push(f.to_vec(), 0.0)?.0);
        }
        out
    } else {
        let (_, model) = resolve_model(repo, python, s.weights.as_deref())?;
        let dev = Device::parse(s.device.as_deref().unwrap_or("cuda:0"))?;
        let mut b = Backend::new(&model, dev)?;
        t = Instant::now();
        if args.restore_logits {
            let mut out = Vec::new();
            for f in input.chunks_exact(F) {
                b.step(f, true)?;
                let i = b.current();
                out.extend_from_slice(bytemuck::cast_slice(&b.download_logits(i)?));
            }
            out
        } else {
            let cuts = match &args.restore_cuts {
                Some(p) => Some(
                    std::fs::read(p)?
                        .into_iter()
                        .map(|c| c != 0)
                        .collect::<Vec<_>>(),
                ),
                None => None,
            };
            restore_sequence(&mut b, &input, &s, cuts.as_deref())?
        }
    };
    eprintln!(
        "OFFLINE frames={n} ms_per_frame={:.3}",
        t.elapsed().as_secs_f64() * 1000.0 / n.max(1) as f64
    );
    std::fs::write(out_path, out)?;
    Ok(())
}
