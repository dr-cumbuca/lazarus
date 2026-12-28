# lazarus-live

Desktop viewer for Lazarus video restoration, written in Rust with egui and wgpu. Inference runs in process with
ONNX Runtime, and frames are uploaded as GPU textures and scaled on the GPU.

## Build

Requires a Rust toolchain (1.95 or newer) on 64-bit Linux and the ONNX Runtime libraries.

~~~bash
cd live
LAZARUS_PYTHON=/path/to/python ./install_onnxruntime.sh
cargo build --release
cargo test --release
~~~

The install script puts ONNX Runtime in `~/.local/lib/lazarus-live/onnxruntime` without root access. It links
CUDA 13 and cuDNN 9 from the given Python environment, or from folders passed as arguments.

## Run

~~~bash
./target/release/lazarus-live --capture
./target/release/lazarus-live --capture /dev/video0 --mode "MJPG 1280x720@60" --output 1080p
./target/release/lazarus-live --capture clip.mp4 --simulate 1280x720
./target/release/lazarus-live clip.mp4 --autoplay
./target/release/lazarus-live --list-captures
./target/release/lazarus-live --help
~~~

Each frame is restored on its own by default. `--temporal` or Settings > Image > Temporal sum enables the
aligned logit sum, which suits still scenes but can ghost moving sprites.

The Rust engine is the default. `--engine python` or Settings > Tools > Engine selects the Python worker, which
needs `LAZARUS_PYTHON` to point at an interpreter with the Lazarus dependencies.

The repository is found from the location of the binary or the working directory. Use `--repo` or
`LAZARUS_REPO` otherwise. Settings are kept in `~/.config/lazarus-live/settings.json`.

See [docs/live_rust.md](../docs/live_rust.md) for the architecture and controls.
