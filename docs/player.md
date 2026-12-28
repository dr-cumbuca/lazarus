# Player

The Lazarus player is a desktop application for watching the restoration as it runs. It is built with
ttkbootstrap and uses a dark theme.

## Launching

~~~bash
pip install -e ".[player]"
lazarus player input.mp4
lazarus-player input.mp4
python -m lazarus.player input.mp4
~~~

All three commands take the same options. Run `lazarus player --help` for the full list.

~~~bash
lazarus player input.mp4 --output 1080p --aspect 4:3 --filter sharp-bilinear --autoplay
lazarus player frames/ --pipeline palette --scene-mode window --view side-by-side
lazarus player --capture /dev/video0 --mode "MJPG 1280x720@60"
lazarus player --list-captures
~~~

## Layout

The window shows the picture and one control bar along the bottom:

- **Open**: a video file, a folder of frames or a capture device.
- **Play / Pause** and the seek bar with the elapsed time.
- **View**: output, side by side, split, difference or capture crop.
- **Settings**: opens or closes the settings panel.
- **Fullscreen**.

Everything else is in the settings panel, which slides in on the right and is closed by default. A side panel
was chosen over a drop-down menu because several options are numeric fields, live statistics or choices whose
effect should be visible on the picture while they are changed. The panel has three tabs:

| tab | contents |
|---|---|
| Image | output resolution, aspect, filter, fullscreen placement; pipeline, scene mode, window, level grid, post filter, input resampling; region selection |
| Source | capture device, capture mode, start and stop, refresh, simulated capture from a file; active area crop; playback speed, loop, frame stepping |
| Tools | compute device, weights; snapshot, export, recording; performance statistics; keyboard shortcuts |

The interface follows the AntiSlopUI guidance adapted to a desktop toolkit: a flat neutral surface with one
teal accent, text labels on every control, a single icon set, no decorative animation and visible error
messages for invalid values.

## Views

| view | shows |
|---|---|
| Output | the restored picture |
| Side by side | input on the left, output on the right |
| Split | output on the left of a draggable divider, input on the right |
| Difference | input, output and the absolute difference amplified four times |
| Capture crop | the raw capture frame with the active area (yellow) and the 240-line grid (blue) |

## Output resolution and fullscreen

Resolution, aspect and filter are the same options as the `--output`, `--aspect` and `--filter` flags of
`lazarus restore` (see [output scaling](output_scaling.md)). With `native`, the picture is fitted to the window
using the chosen aspect and filter. With a scaled resolution, the Output view shows the whole 16:9 canvas.

Fullscreen always shows the restored output alone. The placement option controls its size:

- **Auto**: a scaled output is shown pixel for pixel when it fits the screen, otherwise it is fitted. The native
  output is fitted to the screen.
- **Fit to screen**: always fills the screen while keeping the proportions.
- **Actual pixels**: one output pixel per screen pixel, centred and cropped if larger than the screen. The
  native output is shown at twice its height.

A short hint appears when the mouse moves and hides after two seconds.

## Region

Press **Select** and drag a rectangle over the picture, or drag directly on the input panel of the side-by-side
or difference view. While **Apply only inside the region** is on, only that rectangle shows the restored
pixels. The network always runs on the whole 512x240 working grid, because the Lazarus model expects that size.

## Capture devices

On Linux, V4L2 capture devices (`/dev/video*`) and their modes are listed automatically. A reader thread keeps
only the newest frame, so latency stays low when restoration is slower than the capture. The active 256x224
area of the capture is resampled by area onto the 512x240 working grid on the GPU. The default crop comes from
a calibration at 1280x720 and is scaled to other capture sizes; adjust it in the Source tab.

A video file can act as a simulated capture device (`--capture clip.mp4`, optionally with `--simulate 1280x720`).

## Saving

- **Snapshot** writes the input, the restored output, a side-by-side image, the scaled output when one is
  selected, the raw capture when capturing, and a JSON file with the settings.
- **Export output** writes the restored frames at the selected output resolution to an MP4 while playing.
- **Record capture** writes a side-by-side MP4 of a live capture.

Snapshots and recordings go to `~/lazarus_output` unless `--snapshot-dir` is given.

## Streaming behaviour

The player restores one frame at a time on a background thread and keeps the aligned logit sum between frames.
The plain pipeline and the palette pipeline in `window` mode produce the same frames as the batch pipeline. In
`scene` mode the batch pipeline estimates one palette from the whole scene, including later frames; the player
cannot look ahead, so it estimates the palette from the frames of the current scene seen so far.

Seeking resets the temporal state. Changing the pipeline, grid, post filter, region or output options while
paused reuses the last network result instead of running the network again.

## Keyboard shortcuts

| key | action |
|---|---|
| Space | play or pause |
| Left / Right | previous or next frame |
| F, F11, double click | fullscreen |
| Esc | leave fullscreen, cancel a selection or close the settings |
| V | next view |
| S | settings |
| Ctrl+O | open a video |
| Ctrl+S | snapshot |

## Headless use

~~~bash
lazarus player --make-test test.mp4
lazarus player --bench test.mp4 --frames 100 --output 1080p
lazarus player --bench-capture test.mp4 --simulate 1280x720 --seconds 5
lazarus player test.mp4 --screenshot player.png
~~~
