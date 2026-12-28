//! CPU parts of the post-network pipeline: level grids, scene cuts, palette estimation and the optional
//! output filter. Mirrors lazarus/model.py, temporal.py, palette.py and post.py.

use rayon::prelude::*;

pub const H: usize = 240;
pub const W: usize = 256;
pub const PLANE: usize = H * W;
pub const LOGITS: usize = 96 * PLANE;
pub const ROW0: usize = 32;
pub const ROW1: usize = 232;
pub const CUT_THRESHOLD: f32 = 4.1;
pub const PALETTE_SIZE: usize = 40;

pub const GRID_ROUND: [u8; 32] = [
    0, 8, 16, 25, 33, 41, 49, 58, 66, 74, 82, 90, 99, 107, 115, 123, 132, 140, 148, 156, 165, 173,
    181, 189, 197, 206, 214, 222, 230, 239, 247, 255,
];
pub const GRID_BITS: [u8; 32] = [
    0, 8, 16, 24, 33, 41, 49, 57, 66, 74, 82, 90, 99, 107, 115, 123, 132, 140, 148, 156, 165, 173,
    181, 189, 198, 206, 214, 222, 231, 239, 247, 255,
];

pub fn grid(bits: bool) -> &'static [u8; 32] {
    if bits { &GRID_BITS } else { &GRID_ROUND }
}

fn table(g: &[u8; 32]) -> [bool; 256] {
    let mut t = [false; 256];
    for &v in g {
        t[v as usize] = true;
    }
    t
}

/// Counts of values covered by the bits and round grids on the even columns of a 240x512 RGB frame.
pub fn grid_coverage(frame: &[u8]) -> (u64, u64) {
    let (b, r) = (table(&GRID_BITS), table(&GRID_ROUND));
    let (mut cb, mut cr) = (0, 0);
    for px in frame.chunks_exact(6) {
        for &v in &px[..3] {
            cb += b[v as usize] as u64;
            cr += r[v as usize] as u64;
        }
    }
    (cb, cr)
}

/// Mean absolute difference between two 240x512 RGB frames over the active rows.
pub fn frame_difference(a: &[u8], b: &[u8]) -> f32 {
    let row = 512 * 3;
    let (s, e) = (ROW0 * row, ROW1 * row);
    let sum: u64 = a[s..e]
        .par_chunks(row * 8)
        .zip(b[s..e].par_chunks(row * 8))
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(&p, &q)| p.abs_diff(q) as u64)
                .sum::<u64>()
        })
        .sum();
    sum as f32 / (e - s) as f32
}

pub type Histogram = Vec<u32>;

/// Histogram of the 32^3 level combinations over the active rows. levels: (3,240,256).
pub fn color_histogram(levels: &[u8]) -> Histogram {
    let mut h = vec![0u32; 32768];
    for i in ROW0 * W..ROW1 * W {
        let k = levels[i] as usize * 1024
            + levels[PLANE + i] as usize * 32
            + levels[2 * PLANE + i] as usize;
        h[k] += 1;
    }
    h
}

pub fn add_histogram(acc: &mut Histogram, h: &[u32]) {
    for (a, b) in acc.iter_mut().zip(h) {
        *a += b;
    }
}

/// Local maxima of the histogram within Chebyshev radius 1, in decreasing count order.
pub fn estimate_palette(hist: &[u32], k: usize) -> Vec<[u8; 3]> {
    let k = k.min(256);
    let mut cand: Vec<usize> = Vec::new();
    for (i, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let (r, g, b) = ((i / 1024) as i32, ((i / 32) % 32) as i32, (i % 32) as i32);
        let mut mode = true;
        'n: for dr in -1..=1 {
            for dg in -1..=1 {
                for db in -1..=1 {
                    let (x, y, z) = (r + dr, g + dg, b + db);
                    if (0..32).contains(&x) && (0..32).contains(&y) && (0..32).contains(&z) {
                        if hist[(x * 1024 + y * 32 + z) as usize] > c {
                            mode = false;
                            break 'n;
                        }
                    }
                }
            }
        }
        if mode {
            cand.push(i);
        }
    }
    if cand.is_empty() {
        cand.push(0);
    }
    cand.sort_by(|&a, &b| hist[b].cmp(&hist[a]).then(a.cmp(&b)));
    cand.truncate(k);
    cand.into_iter()
        .map(|i| [(i / 1024) as u8, ((i / 32) % 32) as u8, (i % 32) as u8])
        .collect()
}

/// Per-channel argmax of (3,32,240,256) logits.
pub fn argmax_levels(total: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; 3 * PLANE];
    out.par_chunks_mut(W).enumerate().for_each(|(row, o)| {
        let c = row / H;
        let off = (row % H) * W;
        let base = c * 32 * PLANE + off;
        let mut best = [0f32; W];
        best.copy_from_slice(&total[base..base + W]);
        for l in 1..32 {
            let v = &total[base + l * PLANE..base + l * PLANE + W];
            for x in 0..W {
                if v[x] > best[x] {
                    best[x] = v[x];
                    o[x] = l as u8;
                }
            }
        }
    });
    out
}

/// CPU palette snap with the one-level safety threshold.
pub fn snap_cpu(total: &[f32], levels: &[u8], palette: &[[u8; 3]]) -> Vec<u8> {
    let mut out = levels.to_vec();
    let rows: Vec<Vec<[u8; 3]>> = (0..H)
        .into_par_iter()
        .map(|y| {
            let mut res = Vec::with_capacity(W);
            for x in 0..W {
                let i = y * W + x;
                let mut lse = [0f32; 3];
                for (c, l) in lse.iter_mut().enumerate() {
                    let base = c * 32 * PLANE + i;
                    let m = total[base + levels[c * PLANE + i] as usize * PLANE];
                    let mut s = 0f32;
                    for j in 0..32 {
                        s += (total[base + j * PLANE] - m).exp();
                    }
                    *l = m + s.ln();
                }
                let lp = |c: usize, v: u8| total[(c * 32 + v as usize) * PLANE + i] - lse[c];
                let mut best = f32::NEG_INFINITY;
                let mut pc = palette[0];
                for p in palette {
                    let s = lp(0, p[0]) + lp(1, p[1]) + lp(2, p[2]);
                    if s > best {
                        best = s;
                        pc = *p;
                    }
                }
                let am = [levels[i], levels[PLANE + i], levels[2 * PLANE + i]];
                let close = (0..3).all(|c| pc[c].abs_diff(am[c]) <= 1);
                res.push(if close { pc } else { am });
            }
            res
        })
        .collect();
    for (y, r) in rows.iter().enumerate() {
        for (x, p) in r.iter().enumerate() {
            for c in 0..3 {
                out[c * PLANE + y * W + x] = p[c];
            }
        }
    }
    out
}

/// CPU motion search: returns (dy, dx) per 16x16 block.
pub fn estimate_motion(cur: &[f32], prev: &[f32]) -> Vec<(i32, i32)> {
    const R: i32 = 8;
    const B: usize = 16;
    let (hb, wb) = (H / B, W / B);
    let pw = W + 2 * R as usize;
    let ph = H + 2 * R as usize;
    let mut pp = vec![0f32; pw * ph];
    for y in 0..ph {
        let sy = (y as i32 - R).clamp(0, H as i32 - 1) as usize;
        for x in 0..pw {
            let sx = (x as i32 - R).clamp(0, W as i32 - 1) as usize;
            pp[y * pw + x] = prev[sy * W + sx];
        }
    }
    (0..hb)
        .into_par_iter()
        .flat_map_iter(|by| {
            let pp = &pp;
            let mut best = [f32::INFINITY; W / B];
            let mut arg = [(0i32, 0i32); W / B];
            for dy in -R..=R {
                for dx in -R..=R {
                    let mut acc = [0f32; W];
                    for yy in 0..B {
                        let y = by * B + yy;
                        let c = &cur[y * W..y * W + W];
                        let o = (y as i32 + R + dy) as usize * pw + (R + dx) as usize;
                        let p = &pp[o..o + W];
                        for x in 0..W {
                            acc[x] += (c[x] - p[x]).abs();
                        }
                    }
                    let tb = 1e-4f32 * (dy.abs() + dx.abs()) as f32;
                    for bx in 0..wb {
                        let s: f32 = acc[bx * B..bx * B + B].iter().sum();
                        let cost = s / (B * B) as f32 + tb;
                        if cost < best[bx] {
                            best[bx] = cost;
                            arg[bx] = (dy, dx);
                        }
                    }
                }
            }
            arg.into_iter()
        })
        .collect()
}

/// CPU aligned accumulation: out = align(acc) * valid + logits.
pub fn accumulate_cpu(acc: &[f32], logits: &[f32], motion: &[(i32, i32)]) -> Vec<f32> {
    let mut src = vec![u32::MAX; PLANE];
    for y in 0..H {
        for x in 0..W {
            let (dy, dx) = motion[(y / 16) * (W / 16) + x / 16];
            let (sy, sx) = (y as i32 + dy, x as i32 + dx);
            if sy >= 0 && sy < H as i32 && sx >= 0 && sx < W as i32 {
                src[y * W + x] = (sy as usize * W + sx as usize) as u32;
            }
        }
    }
    let mut out = vec![0f32; LOGITS];
    out.par_chunks_mut(PLANE).enumerate().for_each(|(c, o)| {
        let a = &acc[c * PLANE..(c + 1) * PLANE];
        let l = &logits[c * PLANE..(c + 1) * PLANE];
        for i in 0..PLANE {
            let s = src[i];
            o[i] = if s == u32::MAX { l[i] } else { a[i] + l[i] };
        }
    });
    out
}

/// Optional output filter of lazarus/post.py, on native-grid 8-bit values (3,240,256).
pub fn post_filter(native: &mut [u8], bits: bool) {
    let g = grid(bits);
    let y: Vec<f32> = native.iter().map(|&v| v as f32 / 255.0).collect();
    let at = |c: usize, yy: i32, xx: i32| {
        y[c * PLANE + yy.clamp(0, H as i32 - 1) as usize * W + xx.clamp(0, W as i32 - 1) as usize]
    };
    let mut luma = vec![0f32; PLANE];
    for i in 0..PLANE {
        luma[i] = (0.299 * y[i] + 0.587 * y[PLANE + i] + 0.114 * y[2 * PLANE + i]).clamp(0.0, 1.0);
    }
    let l = |yy: i32, xx: i32| {
        luma[yy.clamp(0, H as i32 - 1) as usize * W + xx.clamp(0, W as i32 - 1) as usize]
    };
    let mut edge = vec![0f32; PLANE];
    edge.par_chunks_mut(W).enumerate().for_each(|(r, e)| {
        let r = r as i32;
        for x in 0..W as i32 {
            let gx = (l(r - 1, x + 1) + 2.0 * l(r, x + 1) + l(r + 1, x + 1)
                - l(r - 1, x - 1)
                - 2.0 * l(r, x - 1)
                - l(r + 1, x - 1))
                / 4.0;
            let gy = (l(r + 1, x - 1) + 2.0 * l(r + 1, x) + l(r + 1, x + 1)
                - l(r - 1, x - 1)
                - 2.0 * l(r - 1, x)
                - l(r - 1, x + 1))
                / 4.0;
            e[x as usize] = ((gx * gx + gy * gy).sqrt() / 0.25).clamp(0.0, 1.0);
        }
    });
    let mut ws = [0f32; 25];
    for dy in -2i32..=2 {
        for dx in -2i32..=2 {
            ws[((dy + 2) * 5 + dx + 2) as usize] =
                (-((dy * dy + dx * dx) as f32) / (2.0 * 1.5 * 1.5)).exp();
        }
    }
    let quant = |v: f32| -> u8 {
        let v = v.clamp(0.0, 1.0) * 255.0;
        let mut i = g.iter().position(|&t| t as f32 >= v).unwrap_or(32);
        i = i.clamp(1, 31);
        let (lo, hi) = (g[i - 1] as f32, g[i] as f32);
        if v - lo <= hi - v { g[i - 1] } else { g[i] }
    };
    let rows: Vec<Vec<u8>> = (0..H)
        .into_par_iter()
        .map(|r| {
            let mut o = vec![0u8; 3 * W];
            let r = r as i32;
            for x in 0..W as i32 {
                let mut e = 0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (yy, xx) = (r + dy, x + dx);
                        if (0..H as i32).contains(&yy) && (0..W as i32).contains(&xx) {
                            e = e.max(edge[yy as usize * W + xx as usize]);
                        }
                    }
                }
                let c0 = [at(0, r, x), at(1, r, x), at(2, r, x)];
                let mut acc = [0f32; 3];
                let mut wt_sum = 0f32;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let u = [
                            at(0, r + dy, x + dx),
                            at(1, r + dy, x + dx),
                            at(2, r + dy, x + dx),
                        ];
                        let d: f32 = (0..3).map(|c| (u[c] - c0[c]) * (u[c] - c0[c])).sum();
                        let wt =
                            ws[((dy + 2) * 5 + dx + 2) as usize] * (-d / (2.0 * 0.03 * 0.03)).exp();
                        wt_sum += wt;
                        for c in 0..3 {
                            acc[c] += u[c] * wt;
                        }
                    }
                }
                for c in 0..3 {
                    let v = ((1.0 - e) * (acc[c] / wt_sum) + e * c0[c]).clamp(0.0, 1.0);
                    o[c * W + x as usize] = quant(v);
                }
            }
            o
        })
        .collect();
    for (r, o) in rows.iter().enumerate() {
        for c in 0..3 {
            native[c * PLANE + r * W..c * PLANE + r * W + W].copy_from_slice(&o[c * W..c * W + W]);
        }
    }
}

/// (3,240,256) levels -> 240x512 RGB, each native pixel doubled horizontally.
pub fn to_rgb(levels: &[u8], bits: bool, filter: bool) -> Vec<u8> {
    let g = grid(bits);
    let mut native: Vec<u8> = levels.iter().map(|&l| g[l as usize & 31]).collect();
    if filter {
        post_filter(&mut native, bits);
    }
    let mut out = vec![0u8; H * 512 * 3];
    out.par_chunks_mut(512 * 3).enumerate().for_each(|(r, o)| {
        for x in 0..W {
            let i = r * W + x;
            let p = [native[i], native[PLANE + i], native[2 * PLANE + i]];
            o[x * 6..x * 6 + 3].copy_from_slice(&p);
            o[x * 6 + 3..x * 6 + 6].copy_from_slice(&p);
        }
    });
    out
}

/// Normalized region -> pixel box (x0, y0, x1, y1), aligned to whole native pixels.
pub fn region_pixels(r: [f32; 4]) -> (usize, usize, usize, usize) {
    let r = r.map(|v| v as f64);
    let (x0, x1) = (r[0].min(r[2]), r[0].max(r[2]));
    let (y0, y1) = (r[1].min(r[3]), r[1].max(r[3]));
    let px0 = (((x0 * 512.0) as i64).div_euclid(2) * 2).clamp(0, 510);
    let px1 = ((-((-(x1 * 512.0).round_ties_even() as i64).div_euclid(2))) * 2)
        .min(512)
        .max(px0 + 2);
    let py0 = ((y0 * 240.0) as i64).clamp(0, 239);
    let py1 = ((y1 * 240.0).round_ties_even() as i64)
        .min(240)
        .max(py0 + 1);
    (px0 as usize, py0 as usize, px1 as usize, py1 as usize)
}

pub fn apply_region(input: &[u8], out: Vec<u8>, region: Option<[f32; 4]>) -> Vec<u8> {
    let Some(r) = region else { return out };
    let (x0, y0, x1, y1) = region_pixels(r);
    let mut mixed = input.to_vec();
    for y in y0..y1 {
        let (a, b) = ((y * 512 + x0) * 3, (y * 512 + x1) * 3);
        mixed[a..b].copy_from_slice(&out[a..b]);
    }
    mixed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_match_the_formulas() {
        for k in 0..32u32 {
            assert_eq!(GRID_ROUND[k as usize] as u32, (k * 255 + 15) / 31);
            assert_eq!(GRID_BITS[k as usize] as u32, (k << 3) | (k >> 2));
        }
    }

    #[test]
    fn coverage_prefers_the_matching_grid() {
        let f = vec![24u8; 240 * 512 * 3];
        let (b, r) = grid_coverage(&f);
        assert!(b > r);
    }

    #[test]
    fn palette_keeps_local_maxima_in_order() {
        let mut h = vec![0u32; 32768];
        h[0] = 10;
        h[1] = 5;
        h[5000] = 20;
        h[9000] = 10;
        let p = estimate_palette(&h, 40);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0], [4, 28, 8]);
        assert_eq!(p[1], [0, 0, 0]);
        assert_eq!(estimate_palette(&h, 2).len(), 2);
        assert_eq!(estimate_palette(&vec![0; 32768], 40), vec![[0, 0, 0]]);
    }

    #[test]
    fn histogram_ignores_black_bars() {
        let mut l = vec![0u8; 3 * PLANE];
        l[0] = 3;
        let h = color_histogram(&l);
        assert_eq!(h[0], 200 * 256);
        assert_eq!(h[3 * 1024], 0);
    }

    #[test]
    fn motion_recovers_a_shift() {
        let mut s = 1u32;
        let prev: Vec<f32> = (0..PLANE)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32
            })
            .collect();
        let mut cur = vec![0f32; PLANE];
        for y in 0..H {
            for x in 0..W {
                let sy = (y + 2).min(H - 1);
                let sx = x.saturating_sub(3);
                cur[y * W + x] = prev[sy * W + sx];
            }
        }
        let m = estimate_motion(&cur, &prev);
        assert_eq!(m[5 * 16 + 5], (2, -3));
    }

    #[test]
    fn region_box_is_pixel_aligned() {
        assert_eq!(region_pixels([0.25, 0.5, 0.75, 1.0]), (128, 120, 384, 240));
        assert_eq!(region_pixels([0.0, 0.0, 0.0, 0.0]), (0, 0, 2, 1));
    }

    #[test]
    fn rgb_doubles_native_pixels() {
        let mut l = vec![0u8; 3 * PLANE];
        l[0] = 31;
        let o = to_rgb(&l, false, false);
        assert_eq!(&o[..6], &[255, 0, 0, 255, 0, 0]);
        assert_eq!(o[6], 0);
    }

    #[test]
    fn post_filter_keeps_flat_images() {
        let mut n = vec![GRID_ROUND[10]; 3 * PLANE];
        post_filter(&mut n, false);
        assert!(n.iter().all(|&v| v == GRID_ROUND[10]));
    }
}
