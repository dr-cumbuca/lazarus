# Lazarus Live (Rust)

`lazarus-live` is a desktop viewer for Lazarus restoration built in Rust with egui and wgpu. The source is in
the `live/` crate. Capture, inference and display all run inside the Rust process; the Python inference worker
remains available as a fallback.

## Architecture

~~~text
capture thread (V4L2 or ffmpeg)  ->  newest raw frame
feeder thread                    ->  crop to 512x240  ->  input ring
inference thread (ONNX Runtime)  ->  restoration      ->  output ring
receiver thread                  ->  newest result    ->  wakes the UI
UI thread (egui + wgpu)          ->  texture upload and GPU composition
~~~

- **Capture.** V4L2 devices are enumerated and read directly through kernel ioctls. MJPEG frames are decoded in
  Rust and YUYV/UYVY frames are converted to RGB. A video file can act as a simulated capture device through an
  ffmpeg pipe.
- **Crop.** The active 256x224 area is resampled by area onto the 512x240 working grid, using the same
  calibration and geometry as the Python player.
- **Inference.** An in-process thread runs the network and the post-network pipeline with ONNX Runtime.
- **Frame exchange.** The feeder only crops and queues a frame when inference is idle, and always uses the
  newest capture, so stale frames are dropped and the interface never waits for inference.
- **Display.** The input and restored frames are uploaded as GPU textures. A WGSL shader composes every view and
  applies nearest or sharp-bilinear scaling.
- **Output scaling.** Inference returns the restored frame on the working grid. The selected output resolution
  is evaluated by the display shader with the same geometry and filters as `lazarus/upscale.py`. Snapshots and
  recordings compute the same scaled canvas on the CPU.

## Rust inference engine

- `weights/lazarus_v1.0.onnx` is the network exported in FP32 (opset 17), including the fixed preprocessing.
  It takes one uint8 240x512 frame and returns the native-level logits and the native luma.
- The aligned logit sum and the palette snap run as small ONNX graphs (`live/graphs/`) embedded in the binary,
  so the logits stay on the GPU. Scene cuts, palette estimation, level grids and the optional post filter run on
  the CPU.
- **Temporal sum.** Off by default, so each frame is restored on its own. The aligned logit sum keeps every
  earlier frame of a scene with full weight, and in live play that leaves ghost trails behind moving sprites and
  stale blocks in the background. Settings > Image > Temporal sum, or `--temporal`, turns it back on for still
  scenes. Like the other panel options, the checkbox takes effect when Apply is pressed. The choice is
  saved in settings.json; settings saved by earlier versions are migrated once to temporal sum off. The Python
  fallback follows the same setting.
- ONNX Runtime uses the CUDA execution provider with TF32 disabled, and the CPU when CUDA is not available.
- In live use the scene palette is estimated from the frames seen so far in the current scene, as in the Python
  player.
- **Models.** Settings > Image > Model (also in Tools) chooses between Lazarus v1.0 (`weights/lazarus_v1.0.onnx`)
  and v19 base (full) (`weights/v19_base_full.onnx`). Applying a new model reloads the ONNX session, and the
  choice is saved.
- Other `.pt` weights are exported once with `python -m lazarus.export_onnx` and cached in
  `~/.cache/lazarus/onnx/`. An `.onnx` file can also be loaded directly.

```bash
python -m lazarus.export_onnx --weights weights/lazarus_v1.0.pt
python -m lazarus.export_onnx --helpers live/graphs
```

### Agreement with PyTorch

Compared with the PyTorch pipeline in full FP32 (no autocast, no TF32) and with the temporal sum on:

| check | result |
|---|---|
| ONNX logits, 124 Super Mario World frames | mean abs diff 0.00027, max 0.19, 99.9993% identical argmax |
| plain output (Super Mario World, Contra III, Donkey Kong Country) | 99.999% identical pixels |
| palette, scene mode | 99.988% to 99.9996% identical pixels |
| palette, window mode | 99.996% to 99.9996% identical pixels |
| post filter, auto grid, live palette modes | 99.996% to 99.999% identical pixels |

Exact-match, 8x8 tile and PSNR scores agree to within 0.001. The default Python pipeline uses FP16 autocast and
TF32 convolutions, which on their own change about 0.5% to 0.8% of the per-frame argmax values relative to full
FP32.

### Python fallback

Settings > Tools > Engine, or `--engine python`, switches to `lazarus/live_worker.py`. It exchanges frames
through the same ring buffers in `/dev/shm` and JSON control lines on stdin and stdout.

## Build and run

~~~bash
cd live
LAZARUS_PYTHON=/path/to/python ./install_onnxruntime.sh
cargo build --release
./target/release/lazarus-live --capture
~~~

`install_onnxruntime.sh` downloads the ONNX Runtime GPU build (CUDA 13) to
`~/.local/lib/lazarus-live/onnxruntime` and links the CUDA 13 and cuDNN 9 libraries from a Python environment
that has the `nvidia-*` packages, or from folders given as arguments. `ORT_DYLIB_PATH` and
`LAZARUS_CUDA_LIBS` override these locations.

`--python` or `LAZARUS_PYTHON` selects the interpreter for the fallback worker and for exporting new weights
(default `python3`). `--repo` or `LAZARUS_REPO` selects the repository when the binary is installed
elsewhere. ffmpeg and ffprobe are needed for video files and recording.

~~~bash
lazarus-live --capture /dev/video0 --mode "MJPG 1280x720@60"
lazarus-live --capture clip.mp4 --simulate 1280x720 --output 1080p
lazarus-live --capture grid.avi --grid-input
lazarus-live clip.mp4 --autoplay --pipeline palette
lazarus-live --engine python --capture
lazarus-live --list-captures
~~~

Settings are saved on exit to `~/.config/lazarus-live/settings.json` and restored on the next launch. Options
given on the command line take precedence. `--no-config` neither loads nor saves them.

## Interface

The window shows the picture and one bar along the bottom with Open, Play or Pause, the live status or seek
bar, the view, Settings and Fullscreen. All other options are in a settings panel on the right, closed by
default.

Changes in the settings panel are staged. Apply sends the full settings to the engine and saves
`settings.json`; Revert discards them. Buttons that run an action, such as Start capture, Snapshot and Record,
still act at once.

| tab | contents |
|---|---|
| Image | resolution, aspect, filter, placement; model, pipeline, scene mode, window, level grid, temporal sum, post filter, resampling; region |
| Source | capture device and mode, start, stop, refresh, simulated capture; active area crop; playback speed, loop, frame stepping |
| Tools | inference engine, compute device, model; snapshot and recording; performance statistics; shortcuts |

Views: Output, Side by side, Split (drag the divider), Difference, Capture crop and Original.

### Original view

Original shows the raw source frame with no processing at all: no model inference, no temporal sum, no
palette and no pipeline upscale. For a capture device or a simulated capture it is the frame as delivered by
the source, before the crop. For a video file or a folder of frames it is the decoded 512x240 frame that
would be fed to the model.

- While Original is shown, inference is paused: captured or decoded frames are not fed to the engine. When
  another view is selected, inference resumes and the engine resets its temporal state as it does at a scene
  cut. A paused video is processed again at its current frame so the restored view catches up.
- Fullscreen keeps Original when it is selected. The other views still show the restored output in
  fullscreen.
- Original is always scaled with nearest-neighbor filtering and follows the Placement option: Auto, Fit to
  screen, Actual pixels or Integer scale. Actual pixels and Integer scale are whole multiples of the source,
  so they are pixel-exact. A 512x240 frame is shown with the picture aspect, as in Capture crop.
- Press O to switch between Original and the previously selected view, in the window or in fullscreen.
  Original is also listed in the View selector and saved with the other settings.
- The statistics overlay (I) reports "Inference paused (Original)" while the view is active.

Fullscreen shows only the restored output, unless the Original view is selected. Placement controls its size: Auto, Fit to screen, Actual pixels or
Integer scale. Integer scale also applies in the window for the native output.

Region: press Select and drag over the picture, or drag on the input panel of Side by side or Difference. Only
that rectangle shows restored pixels.

Snapshots and recordings are saved to `~/lazarus_output` (or `--snapshot-dir`). The snapshot output is written
at the selected resolution, together with the input, a side-by-side image and a JSON file.

| key | action |
|---|---|
| Space | play or pause |
| Left / Right | previous or next frame |
| F, F11, double click | fullscreen |
| Esc | leave fullscreen, cancel a selection or close the settings |
| V | next view |
| O | Original (raw source) on or off |
| S | settings |
| I | statistics overlay |
| Ctrl+O | open a video |
| Ctrl+S | snapshot |

## Testing

~~~bash
cd live && cargo test --release
python -m pytest tests/test_live_worker.py tests/test_export_onnx.py
lazarus-live --capture clip.mp4 --bench --seconds 10
lazarus-live --capture clip.mp4 --screenshot shot.png --seconds 4
~~~
