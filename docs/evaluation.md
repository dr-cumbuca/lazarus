# Evaluation

Test split of the real capture dataset: 14 SNES games, 1605 frames, source images not used in training or
validation. A second evaluation applies simulated horizontal and vertical scrolling to the same frames.

Metrics (native pixels, active rows 32..231):

| metric | definition |
|---|---|
| exact native | share of native pixels whose RGB exactly equals the ground truth |
| 8x8 tiles | share of 8x8 native tiles that are exact in every pixel |
| PSNR | peak signal-to-noise ratio against the ground truth, in dB |
| Delta E | mean CIE76 colour difference per pixel |
| flicker | share of native pixels that change between consecutive frames of a sequence while the ground truth stays the same |

The clean re-implementation in this repository was checked against the original evaluation: on all 1605 test
frames the plain and palette outputs are identical, and the network logits are bit-identical on sampled frames.

Results are listed in the README.
