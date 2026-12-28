# Lazarus 1.2

Lazarus restores retro video that was captured through a cheap composite AV-to-HDMI converter.
It takes the degraded captured frames and returns frames that are closer to the original console output, on the
native colour levels of the console.

The pipeline has three parts:

1. **Network**: a convolutional restoration network with a fixed preprocessing stage, luma and chroma branches,
   a luma-guided chroma filter and a classification head that predicts, for every native pixel and channel, a
   probability over the 32 native levels.
2. **Aligned logit sum**: the logits of consecutive frames are summed over time after aligning the accumulated
   sum to the current frame with block motion estimation. This temporal smoothing reduces flicker and noise.
3. **Optional palette snap**: a palette is estimated from the predictions of a scene (the most frequent colours,
   modes, K=40). A pixel is moved to its best palette colour only if that colour is within 1 native level of the
   plain prediction in every channel (threshold r=1).

Two pipelines are available:

| pipeline | chain |
|---|---|
| `plain` | network + aligned logit sum |
| `palette` | plain + estimated palette snap with threshold r=1 (optional) |

## Installation

~~~bash
pip install -r requirements.txt
pip install -e .
~~~

Python 3.9 or newer, PyTorch, NumPy, OpenCV and Pillow are required. CUDA is used when available; CPU works too.
The optional player also needs ttkbootstrap 2: `pip install -e ".[player]"`.

## Usage

Command line (video file or folder of frames, in temporal order; frames are written as PNG, or as MP4 if the
output ends in .mp4):

~~~bash
lazarus restore input_frames/ output_plain/ --pipeline plain
lazarus restore capture.mp4 restored.mp4 --pipeline palette
lazarus restore capture.mp4 restored.mp4 --pipeline palette --scene-mode window --window 3
~~~

The palette pipeline has two scene modes:

- `scene` (default): one palette per detected scene, estimated over the whole scene. Scene cuts are detected
  automatically from the difference between consecutive frames.
- `window`: causal mode that estimates the palette from the current frame and the previous frames of the same
  scene only (window of 3 by default), so it never uses future frames. Recommended for scrolling content, where
  automatic cut detection can split a scene.

Python:

~~~python
from lazarus import LazarusRestorer, restore

model = LazarusRestorer(pipeline="palette", scene_mode="scene")
clean_frames = model.restore_frames(frames)      # list of uint8 RGB frames, 240x512, temporal order
clean_frames = restore(frames, pipeline="plain")
~~~

Inputs are expected on the 240x512 working grid (the 256x240 native picture doubled horizontally).
Frames of size 240x256 are doubled horizontally; other sizes are resampled unless --no-resize is given.
The output level grid can be chosen with --grid round|bits|auto (default round).

An optional extra filter (--post-filter: native grid + bilateral smoothing outside edges + quantization) is
available but off by default; see [docs/post_filter_ablation.md](docs/post_filter_ablation.md).

### Output resolution

An optional final stage scales the restored native picture to 720p, 1080p, 1440p (2K) or 2160p (4K). It works
after both pipelines and is off by default: `--output native` returns the same 240x512 frames as before.

~~~bash
lazarus restore capture.mp4 restored_1080p.mp4 --pipeline plain --output 1080p
lazarus restore input_frames/ output_720p/ --pipeline palette --output 720p --aspect 4:3
lazarus restore input_frames/ output_4k/ --pipeline palette --output 2160p --aspect 8:7 --filter nearest
lazarus restore capture.mp4 restored_1440p.mp4 --output 1440p --filter sharp-bilinear
~~~

~~~python
from lazarus import LazarusRestorer, scale_output

model = LazarusRestorer(pipeline="palette", output="1080p")   # aspect 4:3, sharp-bilinear by default
frames_1080p = model.restore_frames(frames)                    # each frame is 1080x1920 RGB

native = LazarusRestorer(pipeline="plain").restore_frames(frames)
frame_4k = scale_output(native[0], output="2160p", aspect="8:7", filter="nearest")
~~~

- `--output native|720p|1080p|1440p|2160p` (default `native`).
- `--aspect 4:3|8:7` (default `4:3`). `8:7` keeps square pixels.
- `--filter nearest|sharp-bilinear` (default `sharp-bilinear`): sharp-bilinear upscales by the largest integer
  factor with nearest neighbour and then applies bilinear resampling only for the remaining non-integer factor.

The picture is scaled vertically by the largest integer factor that fits the target height and centred on a 16:9
canvas of the exact target size, with black bars around it:

| output | canvas | vertical scale | picture, aspect 4:3 | picture, aspect 8:7 |
|---|---|---|---|---|
| 720p | 1280x720 | 3x | 896x672 | 768x672 |
| 1080p | 1920x1080 | 4x | 1195x896 | 1024x896 |
| 1440p | 2560x1440 | 6x | 1792x1344 | 1536x1344 |
| 2160p | 3840x2160 | 9x | 2688x2016 | 2304x2016 |

On an RTX 3060 the scaling stage adds only a few milliseconds per frame on the GPU (about 2-3 ms at 1080p and
4-10 ms at 2160p); the full plain pipeline takes about 54 ms per frame at native resolution, 59-62 ms at 1080p
and 72-77 ms at 2160p. Timings: [output scaling](docs/output_scaling.md).

### Player

An interactive desktop player restores a video or a live capture device while you watch:

~~~bash
lazarus player capture.mp4 --output 1080p
lazarus player --capture
python -m lazarus.player capture.mp4 --pipeline palette --view side-by-side
~~~

The main window holds only the picture and a single control bar (open, play or pause, seek, view, settings and
fullscreen). Every other option lives in a collapsible settings panel. Press F or F11 for fullscreen of the
restored output and Esc to leave it. Details: [player](docs/player.md), [Rust live viewer](docs/live_rust.md).

An experimental Rust viewer with GPU display, `lazarus-live`, lives in `live/`. Details: [Lazarus Live (Rust)](docs/live_rust.md).

## Results

Evaluation on the held-out test split of the real capture dataset: 14 SNES games, 1605 frames, images never seen
during training. Metrics are computed on native pixels inside the active area:

- **exact native**: percentage of native pixels whose three channels exactly match the ground truth;
- **8x8 tiles**: percentage of 8x8 native tiles that are entirely exact;
- **PSNR** and **Delta E** (CIE76, per pixel);
- **flicker**: percentage of native pixels that change between consecutive frames while the ground truth does not.

The oracle row snaps the plain prediction to the palette of the ground truth; it is an upper reference, not a
usable pipeline.

### Static

| | exact native % | 8x8 tiles % | PSNR dB | Delta E | flicker % |
|---|---|---|---|---|---|
| captured input | 5.25 | 2.02 | 19.62 | 16.31 | 82.04 |
| Lazarus plain | 32.74 | 11.70 | 26.22 | 6.27 | 9.48 |
| Lazarus palette | 39.21 | 13.97 | 26.18 | 5.97 | 5.39 |
| Lazarus palette window | 39.20 | 13.98 | 26.18 | 5.97 | 6.73 |
| oracle | 64.37 | 20.61 | 26.34 | 4.54 | 2.62 |

| game | plain exact % | palette exact % | plain tiles % | palette tiles % | plain PSNR | palette PSNR | plain Delta E | palette Delta E | plain flicker % | palette flicker % |
|---|---|---|---|---|---|---|---|---|---|---|
| chronotrigger | 19.57 | 23.77 | 3.63 | 4.90 | 26.70 | 26.59 | 6.85 | 6.60 | 11.10 | 6.03 |
| contra3 | 31.30 | 50.07 | 7.28 | 11.97 | 26.28 | 26.32 | 6.54 | 5.69 | 10.87 | 5.83 |
| demonscrest | 42.08 | 44.43 | 21.64 | 23.48 | 27.08 | 26.88 | 4.61 | 4.86 | 7.36 | 4.05 |
| dkc | 15.94 | 18.36 | 0.61 | 0.83 | 26.27 | 26.05 | 6.43 | 6.62 | 10.93 | 5.28 |
| draculax | 33.76 | 44.69 | 5.93 | 12.40 | 28.02 | 28.05 | 5.44 | 4.94 | 8.27 | 3.98 |
| ff6 | 30.71 | 34.49 | 6.24 | 6.51 | 27.83 | 27.66 | 4.87 | 4.66 | 10.37 | 4.80 |
| fzero | 60.51 | 51.41 | 37.39 | 28.57 | 25.65 | 25.47 | 4.94 | 5.30 | 7.51 | 5.45 |
| magicalquest | 24.92 | 41.44 | 5.44 | 9.83 | 25.68 | 25.75 | 7.37 | 6.52 | 10.37 | 5.97 |
| megamanx | 26.82 | 29.57 | 9.98 | 13.01 | 26.75 | 26.68 | 6.14 | 5.98 | 8.79 | 4.72 |
| plok | 42.55 | 51.40 | 12.98 | 20.13 | 27.75 | 27.83 | 4.77 | 4.20 | 8.15 | 4.36 |
| skyblazer | 37.08 | 43.89 | 23.14 | 24.00 | 26.21 | 26.21 | 5.82 | 5.41 | 9.91 | 5.82 |
| smw | 53.77 | 66.90 | 21.39 | 30.10 | 25.66 | 25.78 | 6.04 | 5.46 | 6.10 | 3.38 |
| sunsetriders | 17.26 | 22.02 | 0.68 | 2.02 | 24.98 | 24.91 | 7.77 | 7.52 | 11.07 | 6.36 |
| superturrican | 10.53 | 14.36 | 0.07 | 0.07 | 22.40 | 22.38 | 10.31 | 10.07 | 13.19 | 9.48 |

### Simulated scrolling

| | exact native % | 8x8 tiles % | PSNR dB | Delta E | flicker % |
|---|---|---|---|---|---|
| captured input | 4.74 | 2.55 | 19.72 | 15.83 | 82.38 |
| Lazarus plain | 32.53 | 11.11 | 25.95 | 6.39 | 13.10 |
| Lazarus palette | 39.01 | 13.73 | 25.91 | 6.10 | 7.33 |
| Lazarus palette window | 38.98 | 13.70 | 25.91 | 6.10 | 9.17 |
| oracle | 64.40 | 18.83 | 26.05 | 4.68 | 3.85 |

| game | plain exact % | palette exact % | plain tiles % | palette tiles % | plain PSNR | palette PSNR | plain Delta E | palette Delta E | plain flicker % | palette flicker % |
|---|---|---|---|---|---|---|---|---|---|---|
| chronotrigger | 18.33 | 20.38 | 1.96 | 2.57 | 26.61 | 26.47 | 6.83 | 6.67 | 14.52 | 7.87 |
| contra3 | 31.12 | 50.97 | 5.40 | 9.33 | 26.09 | 26.15 | 6.50 | 5.64 | 14.70 | 7.87 |
| demonscrest | 41.16 | 43.38 | 21.36 | 23.32 | 26.88 | 26.71 | 4.80 | 4.98 | 9.78 | 5.27 |
| dkc | 15.82 | 18.69 | 0.64 | 0.91 | 26.25 | 26.04 | 6.46 | 6.62 | 12.29 | 5.96 |
| draculax | 34.01 | 44.39 | 6.29 | 10.49 | 27.82 | 27.85 | 5.46 | 4.97 | 11.09 | 5.27 |
| ff6 | 27.86 | 32.36 | 4.01 | 4.02 | 27.71 | 27.59 | 4.82 | 4.59 | 16.40 | 7.48 |
| fzero | 61.58 | 52.16 | 36.27 | 28.30 | 25.13 | 24.97 | 5.31 | 5.65 | 10.01 | 7.20 |
| magicalquest | 24.81 | 41.29 | 8.07 | 12.55 | 25.25 | 25.31 | 7.66 | 6.89 | 13.42 | 7.58 |
| megamanx | 26.85 | 29.96 | 13.36 | 17.50 | 26.57 | 26.52 | 6.27 | 6.05 | 12.07 | 6.41 |
| plok | 42.59 | 51.25 | 9.47 | 15.38 | 27.35 | 27.41 | 5.11 | 4.56 | 10.74 | 5.71 |
| skyblazer | 36.08 | 44.10 | 41.06 | 43.54 | 26.26 | 26.26 | 5.74 | 5.29 | 13.26 | 7.71 |
| smw | 55.01 | 67.72 | 20.54 | 28.96 | 24.85 | 24.93 | 6.11 | 5.55 | 8.31 | 4.46 |
| sunsetriders | 17.78 | 23.47 | 0.69 | 2.00 | 24.80 | 24.75 | 7.87 | 7.59 | 16.67 | 9.51 |
| superturrican | 10.15 | 14.06 | 0.26 | 0.27 | 22.15 | 22.14 | 10.53 | 10.35 | 21.78 | 14.51 |


### Palette disclaimer

The palette snap is optional and should be tested per game. It assumes that the colours of a scene are stable
enough for one estimated palette. On the static test split it raises exact pixels from 32.74% to 39.21% and lowers
Delta E from 6.27 to 5.97 and flicker from 9.48% to 5.39%, with PSNR almost unchanged (26.22 to 26.18 dB).
It helps most in games such as smw (53.77% to 66.90% exact), contra3 (31.30% to 50.07%), magicalquest (24.92% to 41.44%)
and plok (42.55% to 51.40%), and it hurts in others: fzero drops from 60.51% to 51.41% exact, and demonscrest and dkc
have a slightly worse Delta E. Check the per-game tables above and
try both pipelines on your own material.

### Examples

![Super Mario World](docs/images/comparison_smw.png)
![Super Mario World crop](docs/images/crop_smw.png)
![Contra III](docs/images/comparison_contra3.png)
![Contra III crop](docs/images/crop_contra3.png)
![Plok](docs/images/comparison_plok.png)
![Plok crop](docs/images/crop_plok.png)

The examples are the best test frame of each game, ranked by the exact-pixel score of the palette pipeline.

## How it was trained / Dataset

- Clean reference frames were produced by running games in an emulator with tool-assisted (TAS) playback.
- These frames were packed into programs (ROMs) generated from the frames, which run on the real console and
  display the frames, so the console itself generates the picture.
- The console video was sent through its composite AV output to a cheap AV-to-HDMI converter and recorded with an
  HDMI capture device. The recorded frames were aligned geometrically with the clean reference frames, giving
  paired degraded/clean examples.
- The network was trained on these real capture pairs. Consecutive frames of the same scene are used by the
  aligned logit sum.
- The dataset cannot be shared because it contains copyrighted game content. This repository contains no ROMs,
  captures or dataset files; the images in this README are illustrative examples only.

![Dataset samples](docs/images/dataset_samples.png)

The current model targets the SNES. The same approach can in principle be applied to other retro consoles.

## Status and future work

This is an initial experiment. The model can still be optimized, for example with quantization and pruning,
to run on smaller hardware such as FPGAs.

More details: [pipeline](docs/pipeline.md), [architecture](docs/architecture.md), [evaluation](docs/evaluation.md),
[limitations](docs/limitations.md), [optional filter ablation](docs/post_filter_ablation.md),
[output scaling](docs/output_scaling.md), [player](docs/player.md).

## Credits

- Ideation and concept: dr-cumbuca.
- Code written with intensive use of Grok.

## License

See [LICENSE](LICENSE). The license is still to be decided (TODO).
