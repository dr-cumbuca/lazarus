//! Settings kept between launches in ~/.config/lazarus-live/settings.json.

use crate::Args;
use crate::layout::{Fit, View};
use crate::worker::{ASPECTS, EngineKind, FILTERS, OUTPUTS, Settings};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub settings: Settings,
    pub engine: Option<EngineKind>,
    pub view: Option<String>,
    pub fit: Option<String>,
    pub stats: bool,
    pub resample: Option<bool>,
    pub capture: Option<String>,
    pub mode: Option<String>,
    pub crop: Option<[f64; 4]>,
    pub size: Option<(u32, u32)>,
    /// Settings format version. Files written before the temporal sum became optional have no version.
    pub version: u32,
}

/// Current settings format. Version 1 turned the temporal sum off by default.
pub const VERSION: u32 = 1;

/// Migrates settings saved by older versions. Returns true when something changed.
pub fn migrate(saved: &mut Saved) -> bool {
    if saved.version >= VERSION {
        return false;
    }
    // Older versions always summed logits over the scene, which ghosts moving sprites.
    saved.settings.temporal = false;
    saved.version = VERSION;
    true
}

pub fn path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".config")
        });
    base.join("lazarus-live").join("settings.json")
}

pub fn load() -> Saved {
    std::fs::read(path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub fn save(s: &Saved) -> std::io::Result<()> {
    let p = path();
    std::fs::create_dir_all(p.parent().unwrap())?;
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(s)?)?;
    std::fs::rename(tmp, p)
}

pub fn name_of<T: ValueEnum>(v: &T) -> Option<String> {
    v.to_possible_value().map(|p| p.get_name().to_string())
}

/// Fills in saved values for every option that was not given on the command line.
pub fn apply(args: &mut Args, saved: &Saved, given: &dyn Fn(&str) -> bool) {
    let s = &saved.settings;
    let pick = |id: &str, dst: &mut String, v: &str, ok: &[&str]| {
        if !given(id) && ok.contains(&v) {
            *dst = v.to_string();
        }
    };
    pick(
        "pipeline",
        &mut args.pipeline,
        &s.pipeline,
        &["plain", "palette"],
    );
    pick(
        "scene_mode",
        &mut args.scene_mode,
        &s.scene_mode,
        &["scene", "window"],
    );
    pick("grid", &mut args.grid, &s.grid, &["round", "bits", "auto"]);
    pick("output", &mut args.output, &s.output, &OUTPUTS);
    pick("aspect", &mut args.aspect, &s.aspect, &ASPECTS);
    pick("filter", &mut args.filter, &s.filter, &FILTERS);
    if !given("window") {
        args.window = s.window.clamp(1, 64);
    }
    if !given("post_filter") {
        args.post_filter = s.post_filter;
    }
    if !given("temporal") {
        args.temporal = s.temporal;
    }
    if !given("weights") {
        args.weights = s
            .weights
            .as_ref()
            .map(PathBuf::from)
            .filter(|p| p.is_file());
    }
    if !given("device") {
        args.device = s.device.clone();
    }
    if !given("engine")
        && let Some(e) = saved.engine
    {
        args.engine = e;
    }
    if !given("view")
        && let Some(v) = saved
            .view
            .as_deref()
            .and_then(|v| View::from_str(v, true).ok())
    {
        args.view = v;
    }
    if !given("fit")
        && let Some(v) = saved
            .fit
            .as_deref()
            .and_then(|v| Fit::from_str(v, true).ok())
    {
        args.fit = v;
    }
    if !given("stats") {
        args.stats = saved.stats;
    }
    if !given("size")
        && let Some((w, h)) = saved.size
        && w >= 860
        && h >= 480
    {
        args.size = (w, h);
    }
    if args.capture.as_deref() == Some("auto")
        && let Some(c) = saved.capture.as_deref()
        && PathBuf::from(c).exists()
    {
        args.capture = Some(c.to_string());
    }
    if args.capture.is_some() && args.capture == saved.capture {
        if !given("mode") {
            args.mode = saved.mode.clone().filter(|m| !m.is_empty());
        }
        if !given("crop") && !args.grid_input {
            args.crop = saved.crop.map(|c| c.to_vec());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn command_line_wins_over_saved_settings() {
        let mut saved = Saved::default();
        saved.settings.output = "1080p".into();
        saved.settings.pipeline = "palette".into();
        saved.engine = Some(EngineKind::Python);
        let mut a = Args::parse_from(["lazarus-live", "--pipeline", "plain"]);
        apply(&mut a, &saved, &|id| id == "pipeline");
        assert_eq!(a.output, "1080p");
        assert_eq!(a.pipeline, "plain");
        assert_eq!(a.engine, EngineKind::Python);
    }

    #[test]
    fn temporal_sum_is_off_unless_saved() {
        let saved: Saved = serde_json::from_str(r#"{"settings":{"pipeline":"plain"}}"#).unwrap();
        let mut a = Args::parse_from(["lazarus-live"]);
        apply(&mut a, &saved, &|_| false);
        assert!(!a.temporal);
        let mut saved = Saved::default();
        saved.settings.temporal = true;
        apply(&mut a, &saved, &|_| false);
        assert!(a.temporal);
    }

    #[test]
    fn old_saved_settings_turn_the_temporal_sum_off() {
        let mut saved: Saved =
            serde_json::from_str(r#"{"settings":{"pipeline":"plain","temporal":true}}"#).unwrap();
        assert!(migrate(&mut saved));
        assert!(!saved.settings.temporal);
        assert_eq!(saved.version, VERSION);
        saved.settings.temporal = true;
        assert!(!migrate(&mut saved));
        assert!(saved.settings.temporal);
        let mut a = Args::parse_from(["lazarus-live"]);
        let old: Saved = serde_json::from_str(r#"{"settings":{"pipeline":"plain"}}"#).unwrap();
        apply(&mut a, &old, &|_| false);
        assert!(!a.temporal);
    }

    #[test]
    fn invalid_saved_values_are_ignored() {
        let mut saved = Saved::default();
        saved.settings.output = "8k".into();
        let mut a = Args::parse_from(["lazarus-live"]);
        apply(&mut a, &saved, &|_| false);
        assert_eq!(a.output, "native");
        assert_eq!(a.engine, EngineKind::Rust);
    }
}
