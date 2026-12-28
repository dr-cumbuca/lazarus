//! Active-area crop: capture frame -> 240x512 working grid by area resampling.
//! Matches lazarus/player/capture.py.

use crate::shm::{GRID_H, GRID_W};

pub const TOP: f64 = 8.0;
const CAL_W: f64 = 1280.0;
const CAL_H: f64 = 720.0;
const AX: f64 = 4.6963701248168945;
const BX: f64 = 36.13167953491211;
const AY: f64 = 3.137906312942505;
const BY: f64 = 6.224241256713867;

/// (x0, x1, y0, y1) of the active 256x224 area in capture pixels.
pub type Crop = [f64; 4];

pub fn default_crop(width: u32, height: u32) -> Crop {
    let sx = width as f64 / CAL_W;
    let sy = height as f64 / CAL_H;
    [
        BX * sx,
        (BX + 256.0 * AX) * sx,
        BY * sy,
        (BY + 224.0 * AY) * sy,
    ]
}

/// Crop that maps a frame already laid out like the working grid one to one.
pub fn grid_crop(width: u32, height: u32) -> Crop {
    let line = height as f64 / GRID_H as f64;
    [0.0, width as f64, TOP * line, (GRID_H as f64 - TOP) * line]
}

pub fn valid_crop(c: &Crop) -> bool {
    c.iter().all(|v| v.is_finite()) && c[1] - c[0] >= 16.0 && c[3] - c[2] >= 16.0
}

pub fn geometry(c: &Crop) -> (f64, f64) {
    ((c[1] - c[0]) / 256.0, (c[3] - c[2]) / 224.0)
}

#[derive(Clone, Debug)]
struct Taps {
    start: usize,
    weights: Vec<f32>,
}

fn area_taps(n_in: usize, a: f64, b: f64, n_out: usize) -> Vec<Taps> {
    let s = (b - a) / n_out as f64;
    (0..n_out)
        .map(|j| {
            let left = a + j as f64 * s;
            let right = a + (j + 1) as f64 * s;
            let lo = left.floor().max(0.0) as i64;
            let hi = (right.ceil() as i64).min(n_in as i64);
            if hi <= lo {
                return Taps {
                    start: 0,
                    weights: Vec::new(),
                };
            }
            let mut weights: Vec<f32> = (lo..hi)
                .map(|i| {
                    let i = i as f64;
                    (right.min(i + 1.0) - left.max(i)).max(0.0) as f32
                })
                .collect();
            let sum: f32 = weights.iter().sum();
            let d = sum.max(1e-6);
            for w in &mut weights {
                *w /= d;
            }
            Taps {
                start: lo as usize,
                weights,
            }
        })
        .collect()
}

pub struct Resampler {
    key: Option<(u32, u32, Crop)>,
    mh: Vec<Taps>,
    mv: Vec<Taps>,
    x_lo: usize,
    x_hi: usize,
    identity: bool,
}

impl Default for Resampler {
    fn default() -> Self {
        Resampler {
            key: None,
            mh: Vec::new(),
            mv: Vec::new(),
            x_lo: 0,
            x_hi: 0,
            identity: false,
        }
    }
}

impl Resampler {
    pub fn apply(&mut self, rgb: &[u8], width: u32, height: u32, crop: Crop, out: &mut [u8]) {
        let key = (width, height, crop);
        if self.key != Some(key) {
            let (ax, ay) = geometry(&crop);
            self.mh = area_taps(width as usize, crop[0], crop[0] + 256.0 * ax, GRID_W);
            self.mv = area_taps(
                height as usize,
                crop[2] - TOP * ay,
                crop[2] + (GRID_H as f64 - TOP) * ay,
                GRID_H,
            );
            let used = self.mh.iter().filter(|t| !t.weights.is_empty());
            self.x_lo = used.clone().map(|t| t.start).min().unwrap_or(0);
            self.x_hi = used.map(|t| t.start + t.weights.len()).max().unwrap_or(0);
            let one = |t: &[Taps]| {
                t.iter()
                    .enumerate()
                    .all(|(i, t)| t.start == i && t.weights == [1.0])
            };
            self.identity = width as usize == GRID_W
                && height as usize == GRID_H
                && one(&self.mh)
                && one(&self.mv);
            self.key = Some(key);
        }
        if self.identity {
            out.copy_from_slice(&rgb[..out.len()]);
            return;
        }
        let w = width as usize;
        let span = (self.x_hi - self.x_lo) * 3;
        let (mh, mv, x_lo) = (&self.mh, &self.mv, self.x_lo);
        const BAND: usize = 60;
        std::thread::scope(|sc| {
            for (b, chunk) in out.chunks_mut(BAND * GRID_W * 3).enumerate() {
                sc.spawn(move || {
                    let mut tmp = vec![0.0f32; span];
                    for (j, row_out) in chunk.chunks_mut(GRID_W * 3).enumerate() {
                        let tv = &mv[b * BAND + j];
                        if tv.weights.is_empty() {
                            row_out.fill(0);
                            continue;
                        }
                        tmp.fill(0.0);
                        for (k, &wt) in tv.weights.iter().enumerate() {
                            let off = ((tv.start + k) * w + x_lo) * 3;
                            for (t, &s) in tmp.iter_mut().zip(&rgb[off..off + span]) {
                                *t += wt * s as f32;
                            }
                        }
                        for (px, th) in row_out.chunks_exact_mut(3).zip(mh) {
                            let mut acc = [0.0f32; 3];
                            if !th.weights.is_empty() {
                                let base = (th.start - x_lo) * 3;
                                for (s, &wt) in tmp[base..base + th.weights.len() * 3]
                                    .chunks_exact(3)
                                    .zip(&th.weights)
                                {
                                    acc[0] += wt * s[0];
                                    acc[1] += wt * s[1];
                                    acc[2] += wt * s[2];
                                }
                            }
                            for c in 0..3 {
                                px[c] = (acc[c] + 0.5).clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_crop_is_identity() {
        let src: Vec<u8> = (0..GRID_W * GRID_H * 3)
            .map(|i| (i * 7 % 251) as u8)
            .collect();
        let mut out = vec![0; src.len()];
        Resampler::default().apply(&src, 512, 240, grid_crop(512, 240), &mut out);
        assert_eq!(src, out);
    }

    #[test]
    fn default_crop_scales() {
        let a = default_crop(1280, 720);
        let b = default_crop(640, 360);
        assert!((a[0] - BX).abs() < 1e-9);
        assert!((b[1] - a[1] / 2.0).abs() < 1e-9);
        assert!(valid_crop(&a));
        assert!(!valid_crop(&[0.0, 10.0, 0.0, 100.0]));
    }

    #[test]
    fn flat_input_stays_flat() {
        let src = vec![100u8; 1280 * 720 * 3];
        let mut out = vec![0; GRID_W * GRID_H * 3];
        Resampler::default().apply(&src, 1280, 720, default_crop(1280, 720), &mut out);
        let mid = &out[100 * GRID_W * 3..101 * GRID_W * 3];
        assert!(mid.iter().all(|&v| v == 100));
    }
}
