# Optional filter: ablation notes

An optional output filter (native grid, bilateral smoothing outside edges, quantization to the native levels) was
tested on top of the plain and palette outputs on the static test split. It is off by default.

| variant | exact % | 8x8 tiles % | PSNR dB | Delta E | flicker % |
|---|---|---|---|---|---|
| plain | 32.74 | 11.70 | 26.22 | 6.27 | 9.48 |
| plain + chroma smoothing | 20.33 | 9.42 | 26.17 | 6.33 | 21.72 |
| plain + de-halo | 28.45 | 11.61 | 25.75 | 6.46 | 15.92 |
| plain + bilateral | 25.29 | 10.03 | 26.27 | 6.20 | 18.94 |
| plain + tile palette (per tile) | 32.66 | 12.90 | 25.42 | 6.40 | 14.42 |
| plain + colour matrix | 1.31 | 0.13 | 26.16 | 6.70 | 9.48 |
| plain + native grid + bilateral + quantization | 32.94 | 12.10 | 26.22 | 6.26 | 9.47 |
| palette | 39.21 | 13.97 | 26.18 | 5.97 | 5.39 |
| palette + bilateral | 38.20 | 13.75 | 26.19 | 5.95 | 7.83 |

Only the combination native grid + bilateral + quantization slightly improves the plain output (+0.2 point of exact
pixels). It is kept as the optional flag --post-filter. The other stages lowered exact pixels or PSNR.
