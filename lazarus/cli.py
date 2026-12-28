"""Command line interface: lazarus restore INPUT OUTPUT --pipeline plain|palette, or lazarus player"""
import argparse
import sys
from pathlib import Path

from . import __version__
from .io_utils import FrameSource, VideoWriter, save_frame, to_grid


def build_parser():
    p = argparse.ArgumentParser(prog="lazarus", description="Restore retro video captured through cheap AV-to-HDMI converters.")
    p.add_argument("--version", action="version", version=f"lazarus {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("restore", help="restore a video file or a folder of frames")
    r.add_argument("input", help="video file or folder of frames (sorted by file name)")
    r.add_argument("output_path", metavar="output", help="output folder for PNG frames, or .mp4 file for a video")
    r.add_argument("--pipeline", choices=("plain", "palette"), default="plain",
                   help="plain: network + aligned logit sum; palette: plain + estimated palette snap (threshold r=1)")
    r.add_argument("--scene-mode", choices=("scene", "window"), default="scene",
                   help="palette only: one palette per detected scene, or a causal window of recent frames")
    r.add_argument("--window", type=int, default=3, help="window length for --scene-mode window (default 3)")
    r.add_argument("--grid", choices=("round", "bits", "auto"), default="round", help="output level grid (default round)")
    r.add_argument("--post-filter", action="store_true", help="optional extra filter, off by default")
    r.add_argument("--weights", default=None, help="weights file (default: weights/lazarus_v1.0.pt)")
    r.add_argument("--device", default=None, help="cuda, cuda:0, cpu (default: CUDA if available)")
    r.add_argument("--no-resize", action="store_true", help="fail instead of resampling frames that are not 512x240 or 256x240")
    r.add_argument("--output", choices=("native", "720p", "1080p", "1440p", "2160p"), default="native",
                   help="final output resolution: native keeps the 240x512 working grid; the others scale the native "
                        "picture and centre it on a 16:9 canvas with black bars (default native)")
    r.add_argument("--aspect", choices=("4:3", "8:7"), default="4:3",
                   help="aspect ratio of the scaled picture: 4:3 (default) or 8:7 (square pixels)")
    r.add_argument("--filter", choices=("nearest", "sharp-bilinear"), default="sharp-bilinear",
                   help="scaling filter: sharp-bilinear (integer nearest upscale, then bilinear for the residual "
                        "factor; default) or nearest")
    r.add_argument("--fps", type=float, default=None, help="frame rate of the output video (default: input frame rate or 60)")
    sub.add_parser("player", add_help=False, help="open the interactive player (lazarus player --help)")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "player":
        from .player.cli import main as player_main
        return player_main(argv[1:])
    a = build_parser().parse_args(argv)
    from .pipeline import LazarusRestorer
    src = FrameSource(a.input)
    model = LazarusRestorer(weights=a.weights, device=a.device, pipeline=a.pipeline, scene_mode=a.scene_mode,
                            window=a.window, grid=a.grid, post_filter=a.post_filter,
                            output=a.output, aspect=a.aspect, filter=a.filter)
    names, frames = [], []
    for name, frame in src:
        names.append(name)
        frames.append(to_grid(frame, resize=not a.no_resize))
    out = Path(a.output_path)
    writer = None
    n = 0
    for name, y in zip(names, model.restore_stream(frames)):
        if out.suffix.lower() == ".mp4":
            if writer is None:
                writer = VideoWriter(out, a.fps or src.fps or 60.0, size=(y.shape[1], y.shape[0]))
            writer.write(y)
        else:
            save_frame(out / f"{name}.png", y)
        n += 1
        if n % 100 == 0:
            print(f"{n} frames", file=sys.stderr, flush=True)
    if writer is not None:
        writer.close()
    print(f"restored {n} frames with the {a.pipeline} pipeline -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
