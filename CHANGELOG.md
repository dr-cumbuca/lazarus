# Changelog

## 1.0.0 - 2026-12-24

- First release of Lazarus.
- Two pipelines: plain (network + aligned logit sum) and palette (plain + estimated palette snap with
  threshold r=1, scene or causal window mode).
- Command line interface (lazarus restore) and Python API (lazarus.restore).
- Release weights weights/lazarus_v1.0.pt with English parameter names.

## 1.1.0 - 2026-12-28

- Optional output scaling stage after the plain and palette pipelines: --output native|720p|1080p|1440p|2160p
  (default native, identical to 1.0), --aspect 4:3|8:7 (default 4:3) and --filter nearest|sharp-bilinear
  (default sharp-bilinear).
- The scaled picture uses the largest integer vertical scale that fits the target height and is centred on a
  16:9 canvas of the exact target size with black bars.
- Python API: output, aspect and filter arguments of LazarusRestorer and restore, plus lazarus.scale_output.
- See docs/output_scaling.md.

## 1.2.0 - 2026-12-28

- New interactive desktop player (lazarus player, lazarus-player or python -m lazarus.player) built with
  ttkbootstrap and a dark theme.
- Opens video files, folders of frames and V4L2 capture devices; a video file can also stand in for a capture
  device.
- Output, side-by-side, split, difference and capture-crop views, plus a fullscreen mode that shows the restored
  output.
- Settings panel for the output resolution, aspect and filter, the pipeline options, region selection, capture
  crop, playback speed, weights, device, snapshots, export, recording and performance statistics.
- Headless benchmarks (--bench, --bench-capture) and capture device listing (--list-captures).
- See docs/player.md.
