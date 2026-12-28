# lazarus-live

Desktop viewer for Lazarus video restoration, written in Rust with egui and wgpu. Frames are uploaded as GPU
textures and scaled on the GPU.

## Build

Requires a Rust toolchain (1.95 or newer) on 64-bit Linux.

~~~bash
cd live
cargo build --release
cargo test --release
~~~

## Run

The viewer starts a Python inference worker from this repository, so point it at a Python interpreter that has
the Lazarus dependencies installed.

~~~bash
export LAZARUS_PYTHON=/path/to/python
./target/release/lazarus-live --capture
./target/release/lazarus-live --capture /dev/video0 --mode "MJPG 1280x720@60" --output 1080p
./target/release/lazarus-live --capture clip.mp4 --simulate 1280x720
./target/release/lazarus-live clip.mp4 --autoplay
./target/release/lazarus-live --list-captures
./target/release/lazarus-live --help
~~~

The repository is found from the location of the binary or the working directory. Use `--repo` or
`LAZARUS_REPO` otherwise.

See [docs/live_rust.md](../docs/live_rust.md) for the architecture, controls and the plan for the next phase.
