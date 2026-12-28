# Output scaling

Lazarus 1.1 adds an optional scaling stage at the end of both pipelines (plain and palette). It turns the
restored native picture into a 720p, 1080p, 1440p (2K) or 2160p (4K) frame. The restoration itself is unchanged:
the network still reconstructs the native pixels, and the scaling only resizes that result. The default,
`native`, returns exactly the same 240x512 frames as Lazarus 1.0.

## Options

| option | values | default | meaning |
|---|---|---|---|
| `--output` | `native`, `720p`, `1080p`, `1440p`, `2160p` | `native` | output resolution |
| `--aspect` | `4:3`, `8:7` | `4:3` | aspect ratio of the scaled picture; `8:7` keeps square pixels |
| `--filter` | `nearest`, `sharp-bilinear` | `sharp-bilinear` | scaling filter |

The same names are keyword arguments of `LazarusRestorer` and of `lazarus.restore`. `lazarus.scale_output`
applies the stage to a frame that was already restored.

## Native picture

The pipeline works on a 240x512 grid in which every native pixel is doubled horizontally. Inside the 240 lines,
the 224-line picture occupies rows 8..231, with 8 black lines above and below. Before scaling, the frame is
reduced to this native 224x256 picture (rows 8..231, even columns). Frames of other sizes are treated as native
already, so other native heights, such as 239 lines or 448 lines in interlaced modes, follow the same rules.

## Geometry

For a native picture of height H and width W and a target canvas of height T:

- vertical scale = the largest integer s with H * s <= T;
- picture height = H * s;
- picture width = picture height * 4/3, rounded to the nearest integer, for aspect 4:3, or W * s for aspect 8:7;
- the picture is centred on a 16:9 canvas of exactly 1280x720, 1920x1080, 2560x1440 or 3840x2160 pixels, and the
  borders are black.

For the 224x256 SNES picture:

| output | canvas | scale | picture 4:3 | picture 8:7 |
|---|---|---|---|---|
| 720p | 1280x720 | 3x | 896x672 | 768x672 |
| 1080p | 1920x1080 | 4x | 1195x896 | 1024x896 |
| 1440p | 2560x1440 | 6x | 1792x1344 | 1536x1344 |
| 2160p | 3840x2160 | 9x | 2688x2016 | 2304x2016 |

Other native heights, same rules:

| native height | output | scale | picture height | picture width 4:3 |
|---|---|---|---|---|
| 239 | 720p | 3x | 717 | 956 |
| 239 | 1080p | 4x | 956 | 1275 |
| 239 | 2160p | 9x | 2151 | 2868 |
| 448 | 720p | 1x | 448 | 597 |
| 448 | 1080p | 2x | 896 | 1195 |
| 448 | 2160p | 4x | 1792 | 2389 |

## Filters

- `nearest`: nearest-neighbour sampling. Output pixel i takes source pixel floor((i + 0.5) * src / dst), which is
  deterministic for non-integer ratios such as the 4:3 width at 1080p. With aspect 8:7 the scale is an integer on
  both axes, so every native pixel becomes an s x s block and downsampling by s recovers the native picture
  exactly.
- `sharp-bilinear` (default): nearest-neighbour upscale by the largest integer factor that fits the picture size
  on each axis, followed by bilinear resampling only for the remaining non-integer factor. The vertical scale is
  always an integer, so the vertical axis stays nearest-neighbour. With aspect 8:7 the horizontal factor is an
  integer too, and sharp-bilinear gives the same result as nearest. With aspect 4:3 the horizontal factor is
  usually not an integer (for example 3.5 at 720p and about 4.67 at 1080p), and the bilinear step stretches the
  integer upscale to the 4:3 width while keeping edges sharper than plain bilinear scaling.

Bilinear resampling uses pixel centres, and values are rounded to the nearest integer (halves to even) and kept
in 0..255.

## Implementation

The scaling runs in torch on the same device as the pipeline, so on CUDA the restored native pixels are scaled on
the GPU without an intermediate copy to the host. If torch is not available or the torch path fails, a NumPy
implementation with the same sampling rules is used; both give identical results in the tests.

## Usage

~~~bash
lazarus restore capture.mp4 restored_1080p.mp4 --pipeline plain --output 1080p
lazarus restore input_frames/ output_4k/ --pipeline palette --output 2160p --aspect 8:7 --filter nearest
~~~

~~~python
from lazarus import LazarusRestorer, scale_output

model = LazarusRestorer(pipeline="plain", output="1440p", aspect="4:3", filter="sharp-bilinear")
frames_1440p = model.restore_frames(frames)          # each frame is 1440x2560 RGB

native = LazarusRestorer(pipeline="plain").restore_frames(frames)
frame_4k = scale_output(native[0], output="2160p")   # scale an already restored frame
~~~

## Speed

Measured on an NVIDIA GeForce RTX 3060 with 48 Super Mario World frames from the held-out test split
(plain and palette pipelines, CUDA). Each value is the median of 3 runs of the full pipeline, in milliseconds
per frame, including the copy of the result back to host memory. The scaling-only column times just the
scaling stage on CUDA, applied to an already restored frame.

| pipeline | output | aspect | filter | full pipeline (ms/frame) | scaling only on CUDA (ms/frame) |
|---|---|---|---|---|---|
| plain | native | - | - | 53.9 | - |
| plain | 1080p | 4:3 | nearest | 59.3 | 1.8 |
| plain | 1080p | 4:3 | sharp-bilinear | 62.3 | 3.2 |
| plain | 1080p | 8:7 | nearest | 59.1 | 1.7 |
| plain | 2160p | 4:3 | nearest | 73.7 | 4.0 |
| plain | 2160p | 4:3 | sharp-bilinear | 77.0 | 10.1 |
| plain | 2160p | 8:7 | nearest | 71.5 | 4.0 |
| palette | native | - | - | 70.4 | - |
| palette | 1080p | 4:3 | nearest | 66.4 | 2.0 |
| palette | 1080p | 4:3 | sharp-bilinear | 65.1 | 3.2 |
| palette | 1080p | 8:7 | nearest | 67.3 | 1.9 |
| palette | 2160p | 4:3 | nearest | 78.8 | 4.0 |
| palette | 2160p | 4:3 | sharp-bilinear | 86.7 | 10.1 |
| palette | 2160p | 8:7 | nearest | 79.4 | 4.0 |

The scaling stage itself costs a few milliseconds per frame on the GPU. Most of the extra end-to-end time at
2160p comes from moving the larger output frame (3840x2160) to host memory. With aspect 8:7, sharp-bilinear
reduces to an integer nearest-neighbour upscale, so it costs about the same as nearest.
