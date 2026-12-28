# Lazarus Live (Rust)

`lazarus-live` is a desktop viewer for Lazarus restoration built in Rust with egui and wgpu. The source is in
the `live/` crate. This is the first phase of the Rust port: capture, interface and display run in Rust, and
inference still runs in a Python worker process.

## Architecture

~~~text
capture thread (V4L2 or ffmpeg)  ->  newest raw frame
feeder thread                    ->  crop to 512x240  ->  shared-memory input ring
Python worker                    ->  restoration      ->  shared-memory output ring
receiver thread                  ->  newest result    ->  wakes the UI
UI thread (egui + wgpu)          ->  texture upload and GPU composition
~~~

- **Capture.** V4L2 devices are enumerated and read directly through kernel ioctls. MJPEG frames are decoded in
  Rust and YUYV/UYVY frames are converted to RGB. A video file can act as a simulated capture device through an
  ffmpeg pipe.
- **Crop.** The active 256x224 area is resampled by area onto the 512x240 working grid, using the same
  calibration and geometry as the Python player.
- **Inference worker.** `lazarus/live_worker.py` is started by the viewer. It keeps the aligned logit sum and the
  palette histograms between frames, like the Python player.
- **Frame exchange.** Two ring buffers live in a shared-memory file under `/dev/shm`. The feeder only crops and
  queues a frame when the worker is idle, and always uses the newest capture, so stale frames are dropped and
  the interface never waits for inference.
- **Control channel.** Settings changes travel as JSON lines on the worker's stdin, and events come back as JSON
  lines on its stdout. Changing weights or the compute device reloads the model.
- **Display.** The input and restored frames are uploaded as GPU textures. A WGSL shader composes every view and
  applies nearest or sharp-bilinear scaling.
- **Output scaling.** The worker returns the restored frame on the working grid. The selected output resolution
  is evaluated by the display shader with the same geometry and filters as `lazarus/upscale.py`, so no 4K canvas
  crosses the process boundary. Snapshots and recordings compute the same scaled canvas on the CPU.

## Build and run

~~~bash
cd live
cargo build --release
LAZARUS_PYTHON=/path/to/python ./target/release/lazarus-live --capture
~~~

`--python` or `LAZARUS_PYTHON` selects the interpreter for the worker (default `python3`). `--repo` or
`LAZARUS_REPO` selects the repository when the binary is installed elsewhere. ffmpeg and ffprobe are needed for
video files and recording.

~~~bash
lazarus-live --capture /dev/video0 --mode "MJPG 1280x720@60"
lazarus-live --capture clip.mp4 --simulate 1280x720 --output 1080p
lazarus-live --capture grid.avi --grid-input
lazarus-live clip.mp4 --autoplay --pipeline palette
lazarus-live --list-captures
~~~

## Interface

The window shows the picture and one bar along the bottom with Open, Play or Pause, the live status or seek
bar, the view, Settings and Fullscreen. All other options are in a settings panel on the right, closed by
default.

| tab | contents |
|---|---|
| Image | resolution, aspect, filter, placement; pipeline, scene mode, window, level grid, post filter, resampling; region |
| Source | capture device and mode, start, stop, refresh, simulated capture; active area crop; playback speed, loop, frame stepping |
| Tools | compute device, weights; snapshot and recording; performance statistics; shortcuts |

Views: Output, Side by side, Split (drag the divider), Difference and Capture crop.

Fullscreen shows only the restored output. Placement controls its size: Auto, Fit to screen, Actual pixels or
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
| S | settings |
| I | statistics overlay |
| Ctrl+O | open a video |
| Ctrl+S | snapshot |

## Testing

~~~bash
cd live && cargo test --release
python -m pytest tests/test_live_worker.py
lazarus-live --capture clip.mp4 --bench --seconds 10
lazarus-live --capture clip.mp4 --screenshot shot.png --seconds 4
~~~

## Phase 2 plan

The next phase removes the Python worker and runs the whole pipeline from Rust:

1. Export the Lazarus network to ONNX and check its logits against PyTorch on reference frames.
2. Run the network with ONNX Runtime through the `ort` crate, using the TensorRT or CUDA execution provider.
3. Port the aligned logit sum, scene cut detection, palette estimation and snapping to Rust, or to GPU compute
   shaders where it pays off.
4. Replace the shared-memory worker with an in-process inference thread behind the same interface.
5. Compare outputs and per-frame timings with the Python pipeline before switching the default.
