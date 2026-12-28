# Pipeline

~~~text
captured frames (240x512 RGB), temporal order
  -> fixed preprocessing (colour calibration, guided chroma filter, edge unsharp mask on luma)
  -> restoration network -> logits (3 channels x 32 native levels) on the native grid (240x256)
  -> aligned logit sum: the accumulated logits of the previous frame are aligned to the current frame by
     block motion vectors (16x16 blocks, search +-8) and added to the current logits; reset at sequence starts
  -> plain:   argmax of the summed logits
     palette: estimate a palette from the argmax colours (modes of the colour histogram, K=40), choose for each
              pixel the palette colour with the largest summed log-probability, and keep it only if every channel
              is within 1 native level of the plain argmax (threshold r=1); otherwise keep the plain argmax
  -> map level indices to 8-bit values and double every native pixel horizontally -> restored frame (240x512 RGB)
  -> optional output scaling: native picture (rows 8..231, even columns) scaled to 720p, 1080p, 1440p or 2160p
     and centred on a 16:9 canvas with black bars (default: off, the 240x512 frame is returned unchanged)
~~~

## Scene handling in the palette pipeline

- `scene` mode: cuts are detected when the mean absolute difference between consecutive input frames (active rows)
  exceeds 4.1. One palette is estimated over all frames of each scene, so this mode uses later frames of the scene.
- `window` mode: the palette of each frame is estimated from that frame and the previous frames of the same scene,
  up to 3 frames by default. It is causal.

The aligned logit sum is reset at the start of each detected scene.

The Rust live viewer leaves the aligned logit sum off by default (see [live_rust](live_rust.md)).

The output scaling stage is described in [output scaling](output_scaling.md).
