"""Inference worker for the Rust live viewer (lazarus-live).

The viewer starts this process and exchanges frames through a shared-memory ring buffer. Control messages are
JSON lines on stdin; events are JSON lines on the original stdout. The worker always takes the newest input
frame, so stale frames are dropped and the viewer never waits for inference.

LazarusRestorer.restore_stream works on a whole list of frames. The worker feeds frames one at a time and keeps
the optional aligned logit sum and the palette histograms between frames, using the same building blocks.
The aligned logit sum is off by default because it ghosts moving sprites in live play.

The worker returns the restored frame on the 240x512 working grid. The viewer applies the output scaling
(output, aspect, filter) on the GPU, so no large scaled canvas crosses the process boundary.
"""
import argparse
import json
import mmap
import os
import queue
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

GRID_H, GRID_W = 240, 512
MAGIC = 0x4C5A4C56
VERSION = 1
HEADER = 4096
IN_SLOTS, IN_HEAD = 4, 64
IN_BYTES = GRID_H * GRID_W * 3
IN_STRIDE = IN_HEAD + IN_BYTES
OUT_SLOTS, OUT_HEAD = 3, 256
GRID_RGBA = GRID_H * GRID_W * 4
OUT_STRIDE = OUT_HEAD + 2 * GRID_RGBA
IN_BASE = HEADER
OUT_BASE = IN_BASE + IN_SLOTS * IN_STRIDE
TOTAL = OUT_BASE + OUT_SLOTS * OUT_STRIDE

# Global header offsets.
OFF_IN_SEQ, OFF_IN_DONE, OFF_OUT_SEQ, OFF_OUT_DONE, OFF_BUSY = 8, 16, 24, 32, 40

OUTPUTS = ("native", "720p", "1080p", "1440p", "2160p")
ASPECTS = ("4:3", "8:7")
FILTERS = ("nearest", "sharp-bilinear")


@dataclass(frozen=True)
class Settings:
    pipeline: str = "plain"
    scene_mode: str = "scene"
    window: int = 3
    grid: str = "round"
    post_filter: bool = False
    temporal: bool = False
    weights: str = None
    device: str = None
    output: str = "native"
    aspect: str = "4:3"
    filter: str = "sharp-bilinear"
    region: tuple = None  # normalized (x0, y0, x1, y1) on the working grid

    def updated(self, values):
        known = {f.name for f in fields(self)}
        clean = {k: v for k, v in values.items() if k in known}
        if "region" in clean:
            clean["region"] = tuple(float(v) for v in clean["region"]) if clean["region"] else None
        for k in ("weights", "device"):
            if k in clean and not clean[k]:
                clean[k] = None
        if "window" in clean:
            clean["window"] = max(1, min(64, int(clean["window"])))
        for k in ("post_filter", "temporal"):
            if k in clean:
                clean[k] = bool(clean[k])
        s = replace(self, **clean)
        for name, allowed in (("pipeline", ("plain", "palette")), ("scene_mode", ("scene", "window")),
                              ("grid", ("round", "bits", "auto")), ("output", OUTPUTS), ("aspect", ASPECTS),
                              ("filter", FILTERS)):
            if getattr(s, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        return s


def region_pixels(region, width=GRID_W, height=GRID_H):
    """Normalized (x0, y0, x1, y1) -> pixel box, horizontally aligned to whole native pixels."""
    x0, x1 = sorted((region[0], region[2]))
    y0, y1 = sorted((region[1], region[3]))
    px0 = max(0, min(width - 2, int(x0 * width) // 2 * 2))
    px1 = max(px0 + 2, min(width, -(-int(round(x1 * width)) // 2) * 2))
    py0 = max(0, min(height - 1, int(y0 * height)))
    py1 = max(py0 + 1, min(height, int(round(y1 * height))))
    return px0, py0, px1, py1


def apply_region(inp, out, region):
    if not region:
        return out
    x0, y0, x1, y1 = region_pixels(region, inp.shape[1], inp.shape[0])
    mixed = inp.copy()
    mixed[y0:y1, x0:x1] = out[y0:y1, x0:x1]
    return mixed


class StreamEngine:
    """One LazarusRestorer plus the temporal state of a live stream."""

    def __init__(self, settings):
        self.restorer = self._build(settings)
        self.settings = self._resolved(settings)
        self.reset()

    def _resolved(self, s):
        from .pipeline import default_weights
        return replace(s, weights=s.weights or str(default_weights()), device=s.device or str(self.restorer.device))

    @staticmethod
    def _build(s):
        from .pipeline import LazarusRestorer
        return LazarusRestorer(weights=s.weights, device=s.device, pipeline=s.pipeline, scene_mode=s.scene_mode,
                               window=s.window, grid=s.grid, post_filter=s.post_filter, output="native",
                               batch_size=1)

    @property
    def device(self):
        return self.restorer.device

    def reset(self):
        from .temporal import AlignedLogitSum
        self.acc = AlignedLogitSum()
        self.prev = None
        self.scene_hist = None
        self.window_hists = deque(maxlen=256)
        self.bits = None
        self.last = None
        self.hist_done = False

    def configure(self, s):
        old = self.settings
        current = self.prev
        s = self._resolved(s)
        rebuilt = (s.weights, s.device) != (old.weights, old.device)
        if rebuilt:
            restorer = self._build(s)
            self.restorer = restorer
            self.reset()
        r = self.restorer
        r.pipeline, r.scene_mode, r.window = s.pipeline, s.scene_mode, s.window
        r.grid, r.post_filter = s.grid, s.post_filter
        if s.grid != old.grid:
            self.bits = None
        if s.pipeline != old.pipeline and not rebuilt:
            self.scene_hist = None
            self.window_hists.clear()
            self.hist_done = False
        self.settings = s
        if s.temporal != old.temporal and not rebuilt and current is not None:
            # Restart from the current frame so a paused picture updates and no stale sum carries over.
            self.reset()
            self.push(current)
        return rebuilt

    def _sync(self):
        import torch
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def push(self, frame, pre_ms=0.0):
        import torch
        from .temporal import frame_difference
        with torch.no_grad():
            r = self.restorer
            t0 = time.perf_counter()
            if self.prev is None or frame_difference(self.prev, frame) > r.cut_threshold:
                self.acc.reset()
                self.scene_hist = None
                self.window_hists.clear()
            self.prev = frame
            t1 = time.perf_counter()
            lg, xp = next(r.frame_logits([frame]))
            if not self.settings.temporal:
                self.acc.reset()
            s = self.acc.step(lg, xp)[0].clone()
            self._sync()
            t2 = time.perf_counter()
            self.last = (frame, s)
            self.hist_done = False
            out = self._decode()
            t3 = time.perf_counter()
        timing = ((t2 - t1) * 1000, pre_ms + (t1 - t0) * 1000, (t3 - t2) * 1000, 0.0)
        return frame, out, timing

    def _decode(self):
        from .model import detect_bits_grid
        from .palette import color_histogram, estimate_palette, snap_with_threshold
        r, cfg = self.restorer, self.settings
        frame, s = self.last
        if cfg.grid == "auto":
            if self.bits is None:
                self.bits = detect_bits_grid([frame[:, 0::2]])
            bits = self.bits
        else:
            bits = cfg.grid == "bits"
        if cfg.pipeline == "palette":
            if not self.hist_done:
                h = color_histogram([s], [r.valid_rows])
                self.scene_hist = h if self.scene_hist is None else self.scene_hist + h
                self.window_hists.append(h)
                self.hist_done = True
            hist = sum(list(self.window_hists)[-cfg.window:]) if cfg.scene_mode == "window" else self.scene_hist
            pal = estimate_palette(hist, r.palette_size, r.palette_radius)
            idx = snap_with_threshold(s, pal, r.threshold_levels)
        else:
            idx = s.argmax(1).permute(1, 2, 0)
        return apply_region(frame, r._to_rgb(idx, bits), cfg.region)

    def redecode(self):
        import torch
        if self.last is None:
            return None
        with torch.no_grad():
            t0 = time.perf_counter()
            out = self._decode()
            t1 = time.perf_counter()
        return self.last[0], out, (0.0, 0.0, (t1 - t0) * 1000, 0.0)


def _rgba_into(dst, rgb):
    import cv2
    cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2RGBA, dst=dst)


class Ring:
    """View of the shared-memory layout created by the viewer."""

    def __init__(self, buf):
        self.buf = buf
        magic, version = struct.unpack_from("<II", buf, 0)
        if magic != MAGIC or version != VERSION:
            raise ValueError("incompatible shared-memory layout")
        self.out_seq = self.u64(OFF_OUT_SEQ)

    def u64(self, off):
        return struct.unpack_from("<Q", self.buf, off)[0]

    def set_u64(self, off, v):
        struct.pack_into("<Q", self.buf, off, v)

    def take_input(self, last):
        """Newest input frame after sequence last, or None."""
        seq = self.u64(OFF_IN_SEQ)
        if seq <= last:
            return None
        base = IN_BASE + (seq % IN_SLOTS) * IN_STRIDE
        slot_seq, frame_id, t_cap, gen, pre = struct.unpack_from("<QQQIf", self.buf, base)
        if slot_seq != seq:
            return None
        frame = np.frombuffer(self.buf, np.uint8, IN_BYTES, base + IN_HEAD).reshape(GRID_H, GRID_W, 3).copy()
        if self.u64(base) != seq:
            return None
        self.set_u64(OFF_BUSY, 1)
        self.set_u64(OFF_IN_DONE, seq)
        return seq, frame, {"frame_id": frame_id, "t_cap": t_cap, "gen": gen, "pre": pre}

    def publish(self, meta, result, s, redecoded=False):
        inp, out, timing = result
        seq = self.out_seq + 1
        base = OUT_BASE + (seq % OUT_SLOTS) * OUT_STRIDE
        self.set_u64(base, 0)
        p = base + OUT_HEAD
        _rgba_into(np.frombuffer(self.buf, np.uint8, GRID_RGBA, p).reshape(GRID_H, GRID_W, 4), inp)
        _rgba_into(np.frombuffer(self.buf, np.uint8, GRID_RGBA, p + GRID_RGBA).reshape(GRID_H, GRID_W, 4), out)
        struct.pack_into("<QQIIIII4fQII", self.buf, base + 8, meta["frame_id"], meta["t_cap"], GRID_W, GRID_H,
                         OUTPUTS.index(s.output), ASPECTS.index(s.aspect), FILTERS.index(s.filter),
                         *timing, time.monotonic_ns(), meta["gen"], int(redecoded))
        self.set_u64(base, seq)
        self.set_u64(OFF_OUT_SEQ, seq)
        self.out_seq = seq


def list_devices():
    import torch
    out = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append({"id": f"cuda:{i}", "label": f"cuda:{i} - {p.name} ({p.total_memory / 2 ** 30:.1f} GB)"})
    out.append({"id": "cpu", "label": "CPU"})
    return out


class Worker:
    def __init__(self, ring, emit):
        self.ring, self.emit = ring, emit
        self.commands = queue.Queue()
        self.engine = None
        self.settings = Settings()
        self.last_in = 0
        self.meta = None
        self.gen = None
        self.paused = False
        self.running = True

    def ready(self):
        from .pipeline import default_weights
        e = self.engine
        self.emit("ready", weights=str(e.settings.weights or default_weights()), device=str(e.device),
                  precision="FP16" if e.restorer.amp else "FP32", devices=list_devices(),
                  settings=asdict(e.settings))

    def handle(self, msg):
        cmd = msg.get("cmd")
        if cmd == "quit":
            self.running = False
        elif cmd == "settings":
            new = self.settings.updated(msg.get("settings", {}))
            if self.engine is None:
                self.emit("status", text="Loading model...")
                self.engine = StreamEngine(new)
                self.settings = self.engine.settings
                self.ready()
                return
            try:
                rebuilt = self.engine.configure(new)
            except Exception:
                self.emit("settings", settings=asdict(self.settings))
                raise
            new = self.engine.settings
            self.settings = new
            if rebuilt:
                self.meta = None
                self.ready()
            else:
                self.emit("configured", settings=asdict(new))
                if self.meta is not None and (self.paused or self.ring.u64(OFF_IN_SEQ) <= self.last_in):
                    res = self.engine.redecode()
                    if res is not None:
                        self.ring.publish(self.meta, res, new, True)
        elif cmd == "reset":
            if self.engine is not None:
                self.engine.reset()
            self.meta = None
        elif cmd == "pause":
            self.paused = bool(msg.get("on"))
        else:
            raise ValueError(f"unknown command {cmd!r}")

    def step(self):
        if self.engine is None or self.paused:
            return False
        item = self.ring.take_input(self.last_in)
        if item is None:
            return False
        seq, frame, meta = item
        self.last_in = seq
        if meta["gen"] != self.gen:
            self.engine.reset()
            self.gen = meta["gen"]
        try:
            res = self.engine.push(frame, meta["pre"])
            self.meta = meta
            self.ring.publish(meta, res, self.settings)
        finally:
            self.ring.set_u64(OFF_BUSY, 0)
        return True

    def run(self):
        while self.running:
            while True:
                try:
                    msg = self.commands.get_nowait()
                except queue.Empty:
                    break
                try:
                    self.handle(msg)
                except Exception as e:  # noqa: BLE001 - reported to the viewer
                    self.emit("error", text=str(e))
            if not self.running:
                break
            try:
                if not self.step():
                    time.sleep(0.0005)
            except Exception as e:  # noqa: BLE001
                self.emit("error", text=f"Inference failed: {e}")
                time.sleep(0.2)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lazarus.live_worker")
    p.add_argument("--shm", required=True, help="shared-memory file created by lazarus-live")
    a = p.parse_args(argv)

    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(kind, **kw):
        proto.write(json.dumps({"event": kind, **kw}) + "\n")

    fd = os.open(a.shm, os.O_RDWR)
    try:
        buf = mmap.mmap(fd, TOTAL)
    finally:
        os.close(fd)
    worker = Worker(Ring(buf), emit)

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                worker.commands.put(json.loads(line))
            except ValueError as e:
                emit("error", text=f"bad control message: {e}")
        worker.commands.put({"cmd": "quit"})

    threading.Thread(target=reader, daemon=True).start()
    emit("hello", version=VERSION)
    try:
        worker.run()
    finally:
        proto.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
