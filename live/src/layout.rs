//! Placement of the picture panels inside the viewport.

use crate::render::*;
use crate::shm::Output;
use crate::worker::OUTPUTS;

pub const ROW0: f32 = 8.0;
pub const ROWS: f32 = 224.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
pub enum View {
    Output,
    SideBySide,
    Split,
    Difference,
    CaptureCrop,
    Original,
}

impl View {
    pub const ALL: [View; 6] = [
        View::Output,
        View::SideBySide,
        View::Split,
        View::Difference,
        View::CaptureCrop,
        View::Original,
    ];
    pub fn label(self) -> &'static str {
        match self {
            View::Output => "Output",
            View::SideBySide => "Side by side",
            View::Split => "Split",
            View::Difference => "Difference",
            View::CaptureCrop => "Capture crop",
            View::Original => "Original",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
pub enum Fit {
    Auto,
    Fit,
    Actual,
    Integer,
}

impl Fit {
    pub const ALL: [Fit; 4] = [Fit::Auto, Fit::Fit, Fit::Actual, Fit::Integer];
    pub fn label(self) -> &'static str {
        match self {
            Fit::Auto => "Auto",
            Fit::Fit => "Fit to screen",
            Fit::Actual => "Actual pixels",
            Fit::Integer => "Integer scale",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub cw: u32,
    pub ch: u32,
    pub w: u32,
    pub h: u32,
    pub x0: u32,
    pub y0: u32,
    pub scale: u32,
}

pub fn output_geometry(output: &str, aspect: &str) -> Option<Geometry> {
    let (cw, ch) = match output {
        "720p" => (1280, 720),
        "1080p" => (1920, 1080),
        "1440p" => (2560, 1440),
        "2160p" => (3840, 2160),
        _ => return None,
    };
    let scale = ch / 224;
    let h = 224 * scale;
    let w = if aspect == "4:3" {
        (h * 4 * 2 + 3) / 6
    } else {
        256 * scale
    };
    Some(Geometry {
        cw,
        ch,
        w,
        h,
        x0: (cw - w) / 2,
        y0: (ch - h) / 2,
        scale,
    })
}

pub fn ratio(aspect: usize) -> f32 {
    if aspect == 0 {
        4.0 / 3.0
    } else {
        256.0 / 224.0
    }
}

/// Rectangle in physical pixels relative to the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct R {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl R {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> R {
        R { x, y, w, h }
    }
    fn arr(self) -> [f32; 4] {
        [self.x, self.y, self.w, self.h]
    }
    fn centered(w: f32, h: f32, vw: f32, vh: f32) -> R {
        R::new(((vw - w) / 2.0).round(), ((vh - h) / 2.0).round(), w, h)
    }
    fn intersect(self, o: R) -> R {
        let x0 = self.x.max(o.x);
        let y0 = self.y.max(o.y);
        let x1 = (self.x + self.w).min(o.x + o.w);
        let y1 = (self.y + self.h).min(o.y + o.h);
        R::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    }
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x <= self.x + self.w && y >= self.y && y <= self.y + self.h
    }
}

fn fit(w: f32, h: f32, mw: f32, mh: f32) -> (f32, f32) {
    let k = (mw / w).min(mh / h);
    ((w * k).round().max(1.0), (h * k).round().max(1.0))
}

pub fn screen_to_grid(x: f32, y: f32, p: R) -> (f32, f32) {
    let u = ((x - p.x) / p.w).clamp(0.0, 1.0);
    let v = ((y - p.y) / p.h).clamp(0.0, 1.0);
    (u, (ROW0 + v * ROWS) / 240.0)
}

pub fn grid_to_screen(u: f32, v: f32, p: R) -> (f32, f32) {
    let row = (v * 240.0).clamp(ROW0, ROW0 + ROWS);
    (p.x + u * p.w, p.y + (row - ROW0) / ROWS * p.h)
}

pub fn normalize_region(a: (f32, f32), b: (f32, f32)) -> Option<[f32; 4]> {
    let r = [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)];
    ((r[2] - r[0]) * (r[3] - r[1]) > 1e-4).then_some(r)
}

#[derive(Default)]
pub struct Scene {
    pub items: Vec<Item>,
    pub panels: Vec<R>,
    pub labels: Vec<(f32, f32, &'static str)>,
    pub split_x: Option<f32>,
    pub raw: Option<R>,
}

pub struct Params {
    pub view: View,
    pub fit: Fit,
    pub fullscreen: bool,
    pub split: f32,
    pub vw: f32,
    pub vh: f32,
    pub gap: f32,
    pub raw: Option<(u32, u32)>,
    pub aspect: usize,
}

/// Picture size of a raw source frame in square pixels. A frame already on the working grid has
/// doubled columns, so it is shown with the picture aspect.
pub fn raw_picture_size(rw: u32, rh: u32, aspect: usize) -> (f32, f32) {
    let w = if (rw, rh) == (512, 240) {
        (rh as f32 * ratio(aspect) * 224.0 / 240.0).round()
    } else {
        rw as f32
    };
    (w, rh as f32)
}

/// Size of the Original view for the placement option. Actual pixels and Integer scale are whole
/// multiples of the picture height, so the nearest-neighbor sampling stays pixel-exact.
pub fn raw_scaled_size(bw: f32, bh: f32, fit_mode: Fit, vw: f32, vh: f32) -> (f32, f32) {
    let k = (vw / bw).min(vh / bh);
    match fit_mode {
        Fit::Actual => (bw, bh),
        Fit::Auto if k >= 1.0 => (bw, bh),
        Fit::Integer if k >= 1.0 => {
            let k = k.floor();
            ((bw * k).round(), bh * k)
        }
        _ => fit(bw, bh, vw, vh),
    }
}

fn item(dst: R, clip: R, src: R, tex: u32, filter: u32, step: u32) -> Item {
    Item {
        dst: dst.arr(),
        src: src.arr(),
        clip: clip.arr(),
        params: [0.0; 4],
        flags: [tex, filter, step, 0],
    }
}

pub fn compose(frame: Option<&Output>, p: &Params) -> Scene {
    let mut s = Scene::default();
    let screen = R::new(0.0, 0.0, p.vw, p.vh);
    // Fullscreen shows the restored output, except in Original, which always shows the raw source.
    let mut view = if p.fullscreen && p.view != View::Original {
        View::Output
    } else {
        p.view
    };
    if view == View::Original {
        if let Some((rw, rh)) = p.raw {
            let (bw, bh) = raw_picture_size(rw, rh, p.aspect);
            let (w, h) = raw_scaled_size(bw, bh, p.fit, p.vw, p.vh);
            let d = R::centered(w, h, p.vw, p.vh);
            s.items.push(item(
                d,
                d.intersect(screen),
                R::new(0.0, 0.0, rw as f32, rh as f32),
                TEX_RAW,
                0,
                1,
            ));
        }
        return s;
    }
    if view == View::CaptureCrop {
        if let Some((rw, rh)) = p.raw {
            // A frame already on the working grid has doubled columns; show it with the picture aspect.
            let aspect = if (rw, rh) == (512, 240) {
                (rh as f32 * ratio(p.aspect) * 224.0 / 240.0).round()
            } else {
                rw as f32
            };
            let (w, h) = fit(aspect, rh as f32, p.vw, p.vh);
            let d = R::centered(w, h, p.vw, p.vh);
            s.items.push(item(
                d,
                d,
                R::new(0.0, 0.0, rw as f32, rh as f32),
                TEX_RAW,
                1,
                1,
            ));
            s.raw = Some(d);
            return s;
        }
        view = View::SideBySide;
    }
    let Some(f) = frame else { return s };
    let filter = f.filter as u32;
    let geom = output_geometry(
        OUTPUTS[f.output.min(4)],
        crate::worker::ASPECTS[f.aspect.min(1)],
    );
    let (out_tex, out_src, out_step) = (TEX_OUT, R::new(0.0, ROW0, 256.0, ROWS), 2);
    let canvas = geom
        .map(|g| [g.w as f32, g.h as f32, 0.0, 0.0])
        .unwrap_or([0.0; 4]);
    let grid_src = R::new(0.0, ROW0, 512.0, ROWS);

    if view == View::Output {
        if let Some(g) = geom {
            let (cw, ch) = (g.cw as f32, g.ch as f32);
            let mode = if p.fullscreen { p.fit } else { Fit::Fit };
            let (w, h) = match mode {
                Fit::Actual => (cw, ch),
                Fit::Auto if cw <= p.vw && ch <= p.vh => (cw, ch),
                Fit::Integer if cw <= p.vw && ch <= p.vh => {
                    let k = (p.vw / cw).min(p.vh / ch).floor().max(1.0);
                    (cw * k, ch * k)
                }
                _ => fit(cw, ch, p.vw, p.vh),
            };
            let d = R::centered(w, h, p.vw, p.vh);
            let (sx, sy) = (w / cw, h / ch);
            let pic = R::new(
                d.x + g.x0 as f32 * sx,
                d.y + g.y0 as f32 * sy,
                g.w as f32 * sx,
                g.h as f32 * sy,
            );
            let mut it = item(
                pic,
                pic.intersect(screen),
                out_src,
                out_tex,
                filter,
                out_step,
            );
            it.params = canvas;
            s.items.push(it);
            s.panels.push(pic);
            return s;
        }
    }

    let n = match view {
        View::SideBySide => 2,
        View::Difference => 3,
        _ => 1,
    } as f32;
    let r = ratio(f.aspect);
    let avail = ((p.vw - p.gap * (n - 1.0)) / n).max(1.0);
    let (pw, ph) = match (view, p.fullscreen, p.fit) {
        (View::Output, true, Fit::Actual) => ((448.0 * r).round(), 448.0),
        (View::Output, _, Fit::Integer) => {
            let k = (avail / (ROWS * r)).min(p.vh / ROWS).floor();
            if k >= 1.0 {
                ((ROWS * k * r).round(), ROWS * k)
            } else {
                fit(ROWS * r, ROWS, avail, p.vh)
            }
        }
        _ => fit(ROWS * r, ROWS, avail, p.vh),
    };
    let total = pw * n + p.gap * (n - 1.0);
    let all = R::centered(total, ph, p.vw, p.vh);
    for i in 0..n as usize {
        s.panels
            .push(R::new(all.x + i as f32 * (pw + p.gap), all.y, pw, ph));
    }
    let mut push = |d: R, clip: R, src: R, tex: u32, step: u32| {
        let mut it = item(d, clip.intersect(screen), src, tex, filter, step);
        if tex == TEX_OUT {
            it.params = canvas;
        }
        s.items.push(it);
    };
    let pn = s.panels.clone();
    match view {
        View::Output => push(pn[0], pn[0], out_src, out_tex, out_step),
        View::SideBySide | View::Difference | View::CaptureCrop => {
            push(pn[0], pn[0], grid_src, TEX_IN, 1);
            push(pn[1], pn[1], out_src, out_tex, out_step);
            s.labels.push((pn[0].x, pn[0].y, "Input"));
            s.labels.push((pn[1].x, pn[1].y, "Output"));
            if view == View::Difference {
                push(pn[2], pn[2], grid_src, TEX_DIFF, 1);
                s.labels.push((pn[2].x, pn[2].y, "Difference x4"));
            }
        }
        // Original returns before this match.
        View::Original => {}
        View::Split => {
            let d = pn[0];
            let cut = (d.w * p.split.clamp(0.0, 1.0)).round();
            if cut > 0.0 {
                push(d, R::new(d.x, d.y, cut, d.h), out_src, out_tex, out_step);
            }
            if cut < d.w {
                push(
                    d,
                    R::new(d.x + cut, d.y, d.w - cut, d.h),
                    grid_src,
                    TEX_IN,
                    1,
                );
            }
            s.split_x = Some(d.x + cut);
            s.labels.push((d.x, d.y, "Output"));
            s.labels.push((d.x + d.w, d.y, "Input"));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_python() {
        let g = output_geometry("1080p", "4:3").unwrap();
        assert_eq!((g.w, g.h, g.scale, g.x0, g.y0), (1195, 896, 4, 362, 92));
        let g = output_geometry("2160p", "8:7").unwrap();
        assert_eq!((g.w, g.h), (2304, 2016));
    }

    #[test]
    fn grid_mapping_roundtrip() {
        let p = R::new(10.0, 20.0, 400.0, 300.0);
        let (u, v) = screen_to_grid(110.0, 170.0, p);
        let (x, y) = grid_to_screen(u, v, p);
        assert!((x - 110.0).abs() < 1e-3 && (y - 170.0).abs() < 1e-3);
    }

    fn params(view: View, fit: Fit, fullscreen: bool, raw: (u32, u32)) -> Params {
        Params {
            view,
            fit,
            fullscreen,
            split: 0.5,
            vw: 1920.0,
            vh: 1080.0,
            gap: 6.0,
            raw: Some(raw),
            aspect: 0,
        }
    }

    #[test]
    fn original_is_kept_in_fullscreen() {
        let s = compose(None, &params(View::Original, Fit::Fit, true, (1280, 720)));
        assert_eq!(s.items.len(), 1);
        let it = &s.items[0];
        assert_eq!(it.flags[0], TEX_RAW);
        assert_eq!(it.flags[1], 0, "nearest filtering");
        // 1280x720 fitted into 1920x1080 is 1.5x.
        assert_eq!(it.dst, [0.0, 0.0, 1920.0, 1080.0]);
        // Other views still fall back to the output in fullscreen.
        let s = compose(
            None,
            &params(View::CaptureCrop, Fit::Fit, true, (1280, 720)),
        );
        assert!(s.items.is_empty());
    }

    #[test]
    fn original_integer_scale_is_pixel_exact() {
        let s = compose(
            None,
            &params(View::Original, Fit::Integer, true, (1280, 720)),
        );
        assert_eq!(s.items[0].dst, [320.0, 180.0, 1280.0, 720.0]);
        let mut p = params(View::Original, Fit::Integer, false, (640, 480));
        p.vw = 2000.0;
        p.vh = 1500.0;
        let s = compose(None, &p);
        assert_eq!(s.items[0].dst, [40.0, 30.0, 1920.0, 1440.0]);
        // A 512x240 working-grid frame keeps the 4:3 picture aspect: 299x240 at 1x.
        assert_eq!(raw_picture_size(512, 240, 0), (299.0, 240.0));
        assert_eq!(raw_picture_size(512, 240, 1), (256.0, 240.0));
        let s = compose(
            None,
            &params(View::Original, Fit::Integer, true, (512, 240)),
        );
        assert_eq!(s.items[0].dst, [362.0, 60.0, 1196.0, 960.0]);
        let s = compose(None, &params(View::Original, Fit::Actual, true, (512, 240)));
        assert_eq!(s.items[0].dst[2..], [299.0, 240.0]);
    }
}
