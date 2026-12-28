"""Lazarus pipelines.

plain   : network -> aligned logit sum -> argmax of the summed logits.
palette : plain + snap to a palette estimated from the aligned-sum predictions (modes, K=40), with threshold r=1:
          the palette colour replaces the plain colour only if every channel is within 1 native level of it.

Aligned logit sums are kept on the CPU (about 24 MB per frame) and only while still needed: the current scene in
'scene' mode, the last window in 'window' mode."""
from pathlib import Path
import numpy as np
import torch

from .model import GRIDS, detect_bits_grid, load_model
from .temporal import AlignedLogitSum, detect_scene_cuts
from .palette import color_histogram, estimate_palette, snap_with_threshold
from .upscale import OutputScaler

# Rows of the 240-line grid that carry picture (top 32 and bottom 8 rows are black bars).
DEFAULT_VALID_ROWS = np.arange(32, 232)
DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "lazarus_v1.0.pt"


def default_weights():
    if DEFAULT_WEIGHTS.exists():
        return DEFAULT_WEIGHTS
    raise FileNotFoundError("weights not found; pass weights=...")


class LazarusRestorer:
    """Restores captured retro frames.

    pipeline: 'plain' or 'palette'.
    scene_mode (palette only): 'scene' (one palette per detected scene, estimated over the whole scene, so it uses
    later frames of the scene) or 'window' (causal: palette from the current frame and the previous window-1 frames
    of the same scene, never from the future).
    grid: output level grid. 'round' (default), 'bits' or 'auto'. The two SNES expansions to 8 bits differ by at most
    one level; 'auto' picks the one that best fits the values of the captured input.
    post_filter: optional extra filter (native grid + bilateral smoothing outside edges + quantization to the native
    levels), off by default.
    output: final scaling stage, 'native' (default, output unchanged on the 240x512 working grid), '720p', '1080p',
    '1440p' or '2160p'. The native picture is scaled by the largest integer vertical factor that fits the target
    height and centred on a 16:9 canvas of the exact target size with black bars.
    aspect: '4:3' (default) or '8:7' (square pixels) for the scaled output.
    filter: 'sharp-bilinear' (default) or 'nearest' for the scaled output.
    """
    def __init__(self, weights=None, device=None, pipeline="plain", scene_mode="scene", window=3, palette_size=40,
                 palette_radius=1, threshold_levels=1, cut_threshold=4.1, grid="round", amp=True, batch_size=8,
                 post_filter=False, output="native", aspect="4:3", filter="sharp-bilinear"):
        if pipeline not in ("plain", "palette"):
            raise ValueError("pipeline must be 'plain' or 'palette'")
        if scene_mode not in ("scene", "window"):
            raise ValueError("scene_mode must be 'scene' or 'window'")
        if grid not in ("auto", "round", "bits"):
            raise ValueError("grid must be 'auto', 'round' or 'bits'")
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(weights or default_weights(), self.device)
        self.pipeline, self.scene_mode, self.window = pipeline, scene_mode, max(1, int(window))
        self.palette_size, self.palette_radius, self.threshold_levels = int(palette_size), int(palette_radius), int(threshold_levels)
        self.cut_threshold = float(cut_threshold)
        self.grid = grid
        self.amp = bool(amp) and self.device.type == "cuda"
        self.batch_size = int(batch_size)
        self.post_filter = bool(post_filter)
        self.scaler = OutputScaler(output=output, aspect=aspect, filter=filter, device=self.device)
        self.output, self.aspect, self.filter = output, aspect, filter
        self.valid_rows = torch.from_numpy(np.isin(np.arange(240), DEFAULT_VALID_ROWS)).to(self.device)

    @torch.no_grad()
    def frame_logits(self, frames):
        """Generator over uint8 (240,512,3) frames -> (logits (1,3,32,240,256), preprocessed input) on the device."""
        frames = list(frames)
        for i in range(0, len(frames), self.batch_size):
            x = torch.from_numpy(np.stack(frames[i:i + self.batch_size])).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                xp = self.model.preprocessed(x)
                lg = self.model(x, xp)
            for k in range(lg.shape[0]):
                yield lg[k:k + 1].float(), xp[k:k + 1].float()

    def _to_rgb(self, idx, bits):
        """idx (240,256,3) level indices -> uint8 (240,512,3), each native pixel doubled horizontally, then the
        optional output scaling stage."""
        if self.post_filter:
            rgb = np.repeat(GRIDS[bool(bits)][idx.cpu().numpy()], 2, axis=1)
            from .post import PostProcessing
            y = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
            y = PostProcessing(grid=True, bilateral=True, quantize_=True)(y, bits_grid=bits)
            rgb = y[0].mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            return self.scaler(rgb)
        if self.scaler.enabled and self.scaler.device is not None and idx.device == self.scaler.device:
            # native grid directly on the device: level lookup, crop to the picture lines, then scaling
            table = torch.from_numpy(GRIDS[bool(bits)].astype(np.uint8)).to(idx.device)
            return self.scaler.scale_native_tensor(table[idx.long()])
        return np.repeat(GRIDS[bool(bits)][idx.cpu().numpy()], 2, axis=1)

    def _flush_scene(self, pending):
        sums = [p[0].to(self.device) for p in pending]
        pal = estimate_palette(color_histogram(sums, [self.valid_rows] * len(sums)), self.palette_size, self.palette_radius)
        return [snap_with_threshold(s, pal, self.threshold_levels) for s in sums]

    @torch.no_grad()
    def restore_stream(self, frames, cuts=None, pipeline=None, scene_mode=None):
        """Generator yielding restored uint8 RGB frames in input order: (240,512,3) for output 'native', or the
        scaled 16:9 canvas for the other output resolutions.
        frames: list of uint8 RGB (240,512,3). cuts: optional list of bool (True = scene start); None = auto detection."""
        pipeline = pipeline or self.pipeline
        scene_mode = scene_mode or self.scene_mode
        frames = [np.ascontiguousarray(f) for f in frames]
        n = len(frames)
        if n == 0:
            return
        if self.grid == "auto":
            bits = detect_bits_grid([f[:, 0::2] for f in frames[:: max(1, n // 32)]])
        else:
            bits = self.grid == "bits"
        if cuts is None:
            cuts = detect_scene_cuts(frames, self.cut_threshold)
        cuts = [bool(c) for c in cuts]
        cuts[0] = True
        acc = AlignedLogitSum()
        pending, window_buf = [], []
        for i, ((lg, xp), cut) in enumerate(zip(self.frame_logits(frames), cuts)):
            if cut:
                acc.reset()
            s = acc.step(lg, xp)[0].clone()
            plain = s.argmax(1).permute(1, 2, 0)
            if pipeline == "plain":
                yield self._to_rgb(plain, bits)
            elif scene_mode == "scene":
                if cut and pending:
                    for o in self._flush_scene(pending):
                        yield self._to_rgb(o, bits)
                    pending = []
                pending.append((s.cpu(), plain))
            else:
                if cut:
                    window_buf = []
                window_buf.append((s, color_histogram([s], [self.valid_rows])))
                window_buf = window_buf[-self.window:]
                pal = estimate_palette(sum(h for _, h in window_buf), self.palette_size, self.palette_radius)
                yield self._to_rgb(snap_with_threshold(s, pal, self.threshold_levels), bits)
        for o in self._flush_scene(pending) if pending else []:
            yield self._to_rgb(o, bits)

    def restore_frames(self, frames, cuts=None, pipeline=None, scene_mode=None):
        """Restore a list of uint8 RGB frames (240,512,3) in temporal order. Returns a list of restored frames."""
        return list(self.restore_stream(frames, cuts, pipeline, scene_mode))


Lazarus = LazarusRestorer


def restore(input_frames, pipeline="plain", **kwargs):
    """Python API: restore a list of uint8 RGB frames (240x512).
    Keyword arguments are those of LazarusRestorer, including output, aspect and filter for the final scaling."""
    return LazarusRestorer(pipeline=pipeline, **kwargs).restore_frames(input_frames)
