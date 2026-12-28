//! Output scaling matching lazarus/upscale.py, used for snapshots and recordings.
//! On screen the same scaling is evaluated by the display shader.

use crate::layout::{Geometry, output_geometry};
use crate::shm::{GRID_H, GRID_W, Output};
use crate::worker::{ASPECTS, FILTERS, OUTPUTS};

struct Axis {
    i0: Vec<usize>,
    i1: Vec<usize>,
    w: Vec<f32>,
}

fn axis(src: usize, dst: usize, nearest: bool) -> Axis {
    let mut a = Axis {
        i0: Vec::with_capacity(dst),
        i1: Vec::with_capacity(dst),
        w: Vec::with_capacity(dst),
    };
    if nearest {
        for i in 0..dst {
            let s = (((2 * i + 1) * src) / (2 * dst)).min(src - 1);
            a.i0.push(s);
            a.i1.push(s);
            a.w.push(0.0);
        }
        return a;
    }
    let k = (dst / src).max(1);
    let virt = src * k;
    for i in 0..dst {
        let s = ((i as f64 + 0.5) * virt as f64 / dst as f64 - 0.5).clamp(0.0, (virt - 1) as f64);
        let i0 = s.floor() as usize;
        let i1 = (i0 + 1).min(virt - 1);
        a.i0.push(i0 / k);
        a.i1.push(i1 / k);
        a.w.push((s - i0 as f64) as f32);
    }
    a
}

/// Scale the native picture of a 240x512 RGBA grid onto the output canvas (RGBA).
pub fn scale_grid(grid: &[u8], g: Geometry, nearest: bool) -> Vec<u8> {
    let (cw, ch) = (g.cw as usize, g.ch as usize);
    let mut out = vec![0u8; cw * ch * 4];
    for p in out.chunks_exact_mut(4) {
        p[3] = 255;
    }
    let ax = axis(256, g.w as usize, nearest);
    let ay = axis(224, g.h as usize, nearest);
    let px = |x: usize, y: usize, c: usize| grid[((y + 8) * GRID_W + x * 2) * 4 + c] as f32;
    let band = 64;
    let pic = &mut out[g.y0 as usize * cw * 4..(g.y0 + g.h) as usize * cw * 4];
    let rows_per = (g.h as usize).div_ceil(8).max(band);
    std::thread::scope(|sc| {
        for (b, chunk) in pic.chunks_mut(rows_per * cw * 4).enumerate() {
            let (ax, ay) = (&ax, &ay);
            sc.spawn(move || {
                for (j, row) in chunk.chunks_mut(cw * 4).enumerate() {
                    let y = b * rows_per + j;
                    let (y0, y1, wy) = (ay.i0[y], ay.i1[y], ay.w[y]);
                    let dst = &mut row[g.x0 as usize * 4..(g.x0 + g.w) as usize * 4];
                    for (x, d) in dst.chunks_exact_mut(4).enumerate() {
                        let (x0, x1, wx) = (ax.i0[x], ax.i1[x], ax.w[x]);
                        for c in 0..3 {
                            let t0 = px(x0, y0, c);
                            let l = t0 + (px(x0, y1, c) - t0) * wy;
                            let t1 = px(x1, y0, c);
                            let r = t1 + (px(x1, y1, c) - t1) * wy;
                            d[c] = (l + (r - l) * wx).round_ties_even().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            });
        }
    });
    out
}

/// The frame at its chosen output resolution (RGBA).
pub fn materialize(o: &Output) -> (u32, u32, Vec<u8>) {
    match output_geometry(OUTPUTS[o.output.min(4)], ASPECTS[o.aspect.min(1)]) {
        Some(g) => (
            g.cw,
            g.ch,
            scale_grid(&o.native, g, FILTERS[o.filter.min(1)] == "nearest"),
        ),
        None => (GRID_W as u32, GRID_H as u32, o.native.to_vec()),
    }
}

pub fn final_size(o: &Output) -> (u32, u32) {
    match output_geometry(OUTPUTS[o.output.min(4)], ASPECTS[o.aspect.min(1)]) {
        Some(g) => (g.cw, g.ch),
        None => (GRID_W as u32, GRID_H as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_canvas() {
        let mut grid = vec![0u8; GRID_W * GRID_H * 4];
        for y in 0..GRID_H {
            for x in 0..GRID_W {
                grid[(y * GRID_W + x) * 4] = (x / 2) as u8;
                grid[(y * GRID_W + x) * 4 + 1] = y as u8;
            }
        }
        let g = output_geometry("720p", "8:7").unwrap();
        let out = scale_grid(&grid, g, true);
        let at = |x: u32, y: u32| &out[((y * g.cw + x) * 4) as usize..][..2];
        assert_eq!(at(g.x0, g.y0), &[0, 8]);
        assert_eq!(at(g.x0 + g.w - 1, g.y0 + g.h - 1), &[255, 231]);
        assert_eq!(at(0, 0), &[0, 0]);
    }
}
