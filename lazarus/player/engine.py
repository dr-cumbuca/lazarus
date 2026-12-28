"""Streaming restoration for the player.

LazarusRestorer.restore_stream works on a whole list of frames. The player feeds frames one at a time and keeps
the aligned logit sum and the palette histograms between calls, reusing the same building blocks.
"""
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..model import detect_bits_grid
from ..palette import color_histogram, estimate_palette, snap_with_threshold
from ..pipeline import LazarusRestorer, default_weights
from ..temporal import AlignedLogitSum, frame_difference
from ..upscale import OutputScaler

GRID_H, GRID_W = 240, 512


@dataclass(frozen=True)
class Settings:
    pipeline: str = "plain"
    scene_mode: str = "scene"
    window: int = 3
    grid: str = "round"
    post_filter: bool = False
    weights: str = None
    device: str = None
    output: str = "native"
    aspect: str = "4:3"
    filter: str = "sharp-bilinear"
    resample: bool = True
    region: tuple = None  # normalized (x0, y0, x1, y1) on the working grid

    def but(self, **kw):
        return replace(self, **kw)


def list_devices():
    """[(label, 'cuda:i' | 'cpu')]: CUDA GPUs first, then the CPU."""
    out = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append((f"cuda:{i} - {p.name} ({p.total_memory / 2 ** 30:.1f} GB)", f"cuda:{i}"))
    out.append(("CPU", "cpu"))
    return out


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
    """Keep the restored pixels inside the region and the input elsewhere."""
    if not region:
        return out
    x0, y0, x1, y1 = region_pixels(region, inp.shape[1], inp.shape[0])
    mixed = inp.copy()
    mixed[y0:y1, x0:x1] = out[y0:y1, x0:x1]
    return mixed


class Stats:
    def __init__(self, n=600):
        self.n = n
        self.reset()

    def reset(self):
        self.inf, self.pre, self.post, self.scale = (deque(maxlen=self.n) for _ in range(4))
        self.count = 0

    def add(self, inf, pre, post, scale):
        self.inf.append(inf)
        self.pre.append(pre)
        self.post.append(post)
        self.scale.append(scale)
        self.count += 1

    def summary(self):
        inf = list(self.inf)
        if not inf:
            return None
        a = np.array(inf)
        pre, post, scale = (float(np.mean(list(d))) for d in (self.pre, self.post, self.scale))
        total = float(a.mean()) + pre + post + scale
        return {"current": float(a[-1]), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)),
                "min": float(a.min()), "max": float(a.max()), "pre": pre, "post": post, "scale": scale,
                "model_fps": 1000 / max(float(a.mean()), 1e-6), "pipeline_fps": 1000 / max(total, 1e-6),
                "n": self.count}


class Engine:
    """Holds one LazarusRestorer and the temporal state of the stream."""

    def __init__(self, settings=None, restorer=None):
        self.settings = settings or Settings()
        self.stats = Stats()
        self.restorer = restorer or self._build(self.settings)
        self.scaler = self._scaler(self.settings)
        self.reset()

    @staticmethod
    def _build(s):
        return LazarusRestorer(weights=s.weights, device=s.device, pipeline=s.pipeline, scene_mode=s.scene_mode,
                               window=s.window, grid=s.grid, post_filter=s.post_filter, output="native",
                               batch_size=1)

    def _scaler(self, s):
        return OutputScaler(s.output, s.aspect, s.filter, device=self.restorer.device)

    @property
    def device(self):
        return self.restorer.device

    @property
    def weights(self):
        return str(self.settings.weights or default_weights())

    def reset(self):
        self.acc = AlignedLogitSum()
        self.prev = None
        self.scene_hist = None
        self.window_hists = deque(maxlen=256)
        self.bits = None
        self.last = None  # (input frame, aligned sum)
        self.hist_done = False
        self.warmup = 3

    def configure(self, s):
        """Apply new settings. Returns True when the model had to be rebuilt."""
        old = self.settings
        rebuilt = (s.weights, s.device) != (old.weights, old.device)
        if rebuilt:
            self.restorer = self._build(s)
            self.stats.reset()
            self.reset()
        r = self.restorer
        r.pipeline, r.scene_mode, r.window = s.pipeline, s.scene_mode, max(1, int(s.window))
        r.grid, r.post_filter = s.grid, bool(s.post_filter)
        if s.grid != old.grid:
            self.bits = None
        if rebuilt or (s.output, s.aspect, s.filter) != (old.output, old.aspect, old.filter):
            self.scaler = self._scaler(s)
        if s.pipeline != old.pipeline and not rebuilt:
            self.scene_hist = None
            self.window_hists.clear()
            self.hist_done = False
        self.settings = s
        return rebuilt

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def push(self, frame, pre_ms=0.0):
        """Restore the next frame of the stream. frame: uint8 RGB (240, 512, 3)."""
        r = self.restorer
        frame = np.ascontiguousarray(frame)
        t0 = time.perf_counter()
        cut = self.prev is None or frame_difference(self.prev, frame) > r.cut_threshold
        if cut:
            self.acc.reset()
            self.scene_hist = None
            self.window_hists.clear()
        self.prev = frame
        t1 = time.perf_counter()
        lg, xp = next(r.frame_logits([frame]))
        s = self.acc.step(lg, xp)[0].clone()
        self._sync()
        t2 = time.perf_counter()
        self.last = (frame, s)
        self.hist_done = False
        out = self._decode()
        t3 = time.perf_counter()
        final = self.scaler(out)
        t4 = time.perf_counter()
        timing = {"inf": (t2 - t1) * 1000, "pre": pre_ms + (t1 - t0) * 1000, "post": (t3 - t2) * 1000,
                  "scale": (t4 - t3) * 1000}
        if self.warmup > 0:
            self.warmup -= 1
        else:
            self.stats.add(timing["inf"], timing["pre"], timing["post"], timing["scale"])
        return frame, out, final, timing

    @torch.no_grad()
    def _decode(self):
        r, s_cfg = self.restorer, self.settings
        frame, s = self.last
        if s_cfg.grid == "auto":
            if self.bits is None:
                self.bits = detect_bits_grid([frame[:, 0::2]])
            bits = self.bits
        else:
            bits = s_cfg.grid == "bits"
        if s_cfg.pipeline == "palette":
            if not self.hist_done:
                h = color_histogram([s], [r.valid_rows])
                self.scene_hist = h if self.scene_hist is None else self.scene_hist + h
                self.window_hists.append(h)
                self.hist_done = True
            if s_cfg.scene_mode == "window":
                hist = sum(list(self.window_hists)[-max(1, int(s_cfg.window)):])
            else:
                hist = self.scene_hist
            pal = estimate_palette(hist, r.palette_size, r.palette_radius)
            idx = snap_with_threshold(s, pal, r.threshold_levels)
        else:
            idx = s.argmax(1).permute(1, 2, 0)
        out = r._to_rgb(idx, bits)
        return apply_region(frame, out, s_cfg.region)

    def redecode(self):
        """Recompute the last output with the current settings without running the network again."""
        if self.last is None:
            return None
        t0 = time.perf_counter()
        out = self._decode()
        t1 = time.perf_counter()
        final = self.scaler(out)
        t2 = time.perf_counter()
        return self.last[0], out, final, {"inf": 0.0, "pre": 0.0, "post": (t1 - t0) * 1000, "scale": (t2 - t1) * 1000}
