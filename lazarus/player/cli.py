"""Command line entry of the Lazarus player."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..upscale import ASPECTS, FILTERS, OUTPUTS
from .display import FITS, VIEWS


def _size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def build_parser(prog="lazarus player"):
    p = argparse.ArgumentParser(prog=prog, description="Interactive viewer for Lazarus video restoration.")
    p.add_argument("path", nargs="?", help="video file or folder of frames to open")
    p.add_argument("--video", help="video file or folder of frames to open")
    p.add_argument("--weights", default=None, help="weights file (default: weights/lazarus_v1.0.pt)")
    p.add_argument("--device", default=None, help="cuda:0, cpu (default: CUDA if available)")
    p.add_argument("--pipeline", choices=("plain", "palette"), default="plain")
    p.add_argument("--scene-mode", choices=("scene", "window"), default="scene")
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--grid", choices=("round", "bits", "auto"), default="round")
    p.add_argument("--post-filter", action="store_true")
    p.add_argument("--no-resize", action="store_true", help="reject frames that are not 512x240 or 256x240")
    p.add_argument("--output", choices=OUTPUTS, default="native", help="output resolution (default native)")
    p.add_argument("--aspect", choices=ASPECTS, default="4:3")
    p.add_argument("--filter", choices=FILTERS, default="sharp-bilinear")
    p.add_argument("--view", choices=VIEWS, default="output", help="initial view mode")
    p.add_argument("--split", action="store_true", help="start in the split comparison view")
    p.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    p.add_argument("--fit", choices=FITS, default="auto", help="fullscreen placement of the output")
    p.add_argument("--autoplay", action="store_true", help="start playing the opened video")
    p.add_argument("--capture", nargs="?", const="auto",
                   help="start a capture device (/dev/videoN, empty for the first one, or a video as a simulated device)")
    p.add_argument("--mode", help="capture mode, e.g. 'MJPG 1280x720@60'")
    p.add_argument("--crop", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                   help="active 256x224 area in capture pixels")
    p.add_argument("--simulate", type=_size, help="resize a simulated capture source to WxH")
    p.add_argument("--no-pace", action="store_true", help="read a simulated capture source as fast as possible")
    p.add_argument("--list-captures", action="store_true", help="list V4L2 capture devices and their modes")
    p.add_argument("--bench", metavar="VIDEO", help="headless benchmark on a video")
    p.add_argument("--frames", type=int, default=300, help="frames for --bench")
    p.add_argument("--bench-capture", metavar="SOURCE", help="headless capture benchmark on /dev/videoN or a video")
    p.add_argument("--seconds", type=float, default=10, help="duration of --bench-capture")
    p.add_argument("--snapshot-dir", help="folder for snapshots and recordings (default ~/lazarus_output)")
    p.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="normalized region 0..1 on the working grid")
    p.add_argument("--make-test", metavar="PATH", help="write a short synthetic test video")
    p.add_argument("--screenshot", metavar="PATH", help="open, play briefly, save a screenshot and exit")
    p.add_argument("--theme", default=None, help="ttkbootstrap theme name (default: the Lazarus dark theme)")
    return p


def settings_from(a):
    from .engine import Settings
    return Settings(pipeline=a.pipeline, scene_mode=a.scene_mode, window=a.window, grid=a.grid,
                    post_filter=a.post_filter, weights=a.weights, device=a.device, output=a.output,
                    aspect=a.aspect, filter=a.filter, resample=not a.no_resize,
                    region=tuple(a.region) if a.region else None)


def make_test_video(path, n=120, fps=60):
    """Synthetic 512x240 clip with scrolling blocks and noise."""
    from ..io_utils import VideoWriter
    rng = np.random.default_rng(0)
    base = np.zeros((240, 512, 3), np.uint8)
    for y in range(8, 232, 16):
        for x in range(0, 512, 32):
            base[y:y + 16, x:x + 32] = rng.integers(20, 236, 3)
    w = VideoWriter(path, fps)
    for i in range(n):
        f = np.roll(base, 2 * i, axis=1).astype(np.int16) + rng.integers(-12, 13, base.shape)
        w.write(np.clip(f, 0, 255).astype(np.uint8))
    w.close()
    return str(path)


def bench(video, settings, frames=300):
    from .engine import Engine
    from .session import MediaFile, prepare
    eng = Engine(settings)
    media = MediaFile(video)
    done = 0
    try:
        while done < frames:
            t0 = time.perf_counter()
            rgb = media.read()
            if rgb is None:
                if done == 0:
                    raise ValueError(f"no frames in {video}")
                media.seek(0)
                eng.reset()
                eng.warmup = 0
                continue
            grid = prepare(rgb, settings.resample)
            eng.push(grid, (time.perf_counter() - t0) * 1000)
            done += 1
    finally:
        media.close()
    s = eng.stats.summary()
    if s is None:
        print("[bench] too few frames; use more than 3")
        return s
    print(f"[bench] {eng.device} {settings.pipeline} output={settings.output} n={s['n']} "
          f"inference ms: mean={s['mean']:.2f} p95={s['p95']:.2f} min={s['min']:.2f} max={s['max']:.2f} | "
          f"pre={s['pre']:.2f} post={s['post']:.2f} scale={s['scale']:.2f} | "
          f"fps model={s['model_fps']:.1f} pipeline={s['pipeline_fps']:.1f} video={media.fps:.1f}", flush=True)
    return s


def bench_capture(src, settings, seconds=10, mode=None, simulate=None, pace=True, crop=None, snapshot_dir=None):
    from .session import Session
    ses = Session(settings, snapshot_dir).start()
    ses.send("capture", src, mode, simulate, pace, crop)
    t0 = time.time()
    reset = False
    try:
        while time.time() - t0 < seconds + 2:
            time.sleep(0.05)
            while not ses.events.empty():
                kind, value = ses.events.get()
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "capture" and value:
                    t0 = time.time()
            if not reset and time.time() - t0 > 2:
                ses.send("reset_stats")
                reset = True
        result = ses.stats()
        if snapshot_dir:
            ses.send("snapshot", snapshot_dir)
            end = time.time() + 10
            while time.time() < end:
                kind, value = ses.events.get(timeout=10)
                if kind == "snapshot":
                    result["snapshot"] = value
                    break
        print("CAPTURE", json.dumps(result, default=str), flush=True)
        return result
    finally:
        ses.stop()


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.video = a.video or a.path
    if a.split:
        a.view = "split"
    from . import capture as C
    if a.make_test:
        print(make_test_video(a.make_test))
        return 0
    if a.list_captures:
        C.print_devices()
        return 0
    if a.bench:
        bench(a.bench, settings_from(a), a.frames)
        return 0
    if a.bench_capture:
        bench_capture(a.bench_capture, settings_from(a), a.seconds, C.parse_mode(a.mode) if a.mode else None,
                      a.simulate, not a.no_pace, a.crop, a.snapshot_dir)
        return 0
    if a.snapshot_dir:
        a.snapshot_dir = str(Path(a.snapshot_dir).expanduser())
    from .app import run
    run(a)
    return 0
