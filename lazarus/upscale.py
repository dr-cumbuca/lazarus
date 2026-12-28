"""Output scaling stage applied after the plain or palette pipeline.

The restored frame is first reduced to the native pixel grid, then scaled to a 16:9 canvas
(720p, 1080p, 1440p or 2160p) with black bars, or left unchanged ('native').

Native grid: the pipeline output is the 240x512 working grid, where every native pixel is doubled
horizontally and the 224-line picture occupies rows 8..231 (8 black lines above and below).
That frame is reduced to 224x256. Frames of other sizes are treated as native already, so other
native heights (for example 239 lines or 448 lines in interlaced modes) are handled generically.

Geometry, for a native frame of height H and width W:
  scale  = largest integer with H * scale <= target height
  height = H * scale
  width  = height * 4/3 rounded to the nearest integer (aspect 4:3), or W * scale (aspect 8:7,
           square pixels)
  the picture is centred on a 16:9 canvas of the exact target size; the borders are black.

Filters:
  nearest        : nearest-neighbour sampling, source index = floor((i + 0.5) * src / dst)
  sharp-bilinear : nearest-neighbour integer upscale by the largest integer factor that fits the
                   picture size on each axis, then bilinear resampling for the remaining
                   non-integer factor (bilinear uses pixel centres, like align_corners=False)

The computation runs in torch (on the CUDA device when the pipeline runs on CUDA) and falls back to
NumPy when torch is not available or fails.
"""
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - numpy fallback
    torch = None

OUTPUT_SIZES = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "2160p": (3840, 2160),
}
OUTPUTS = ("native",) + tuple(OUTPUT_SIZES)
ASPECTS = ("4:3", "8:7")
FILTERS = ("nearest", "sharp-bilinear")

WORKING_GRID = (240, 512)
NATIVE_ROWS = (8, 232)  # 224 picture lines inside the 240-line working grid


def to_native(frame):
    """Return the native-grid view of a restored frame (see module docstring)."""
    h, w = frame.shape[:2]
    if (h, w) == WORKING_GRID:
        return frame[NATIVE_ROWS[0]:NATIVE_ROWS[1], 0::2]
    if (h, w) == (WORKING_GRID[0], WORKING_GRID[1] // 2):
        return frame[NATIVE_ROWS[0]:NATIVE_ROWS[1]]
    return frame


def output_geometry(native_h, native_w, output, aspect="4:3"):
    """Return dict with canvas size, picture size, integer vertical scale and placement offsets."""
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}")
    if aspect not in ASPECTS:
        raise ValueError(f"aspect must be one of {ASPECTS}")
    if output == "native":
        return None
    cw, ch = OUTPUT_SIZES[output]
    scale = ch // int(native_h)
    if scale < 1:
        raise ValueError(f"native height {native_h} does not fit in {output}")
    ph = int(native_h) * scale
    if aspect == "4:3":
        pw = (ph * 4 * 2 + 3) // 6  # round(ph * 4 / 3), halves rounded up
    else:
        pw = int(native_w) * scale
    if pw > cw or ph > ch:
        raise ValueError(f"scaled picture {pw}x{ph} does not fit in the {output} canvas {cw}x{ch}")
    return dict(canvas_w=cw, canvas_h=ch, width=pw, height=ph, scale=scale,
                x0=(cw - pw) // 2, y0=(ch - ph) // 2)


def _nearest_index(src, dst):
    i = np.arange(dst, dtype=np.int64)
    return np.minimum(((2 * i + 1) * src) // (2 * dst), src - 1)


def _linear_weights(src, dst):
    i = np.arange(dst, dtype=np.float64)
    s = (i + 0.5) * src / dst - 0.5
    s = np.clip(s, 0, src - 1)
    i0 = np.floor(s).astype(np.int64)
    i1 = np.minimum(i0 + 1, src - 1)
    w = s - i0
    return i0, i1, w


# ---------------------------------------------------------------- torch backend
def _t_nearest(x, oh, ow):
    h, w = x.shape[:2]
    ri = torch.from_numpy(_nearest_index(h, oh)).to(x.device)
    ci = torch.from_numpy(_nearest_index(w, ow)).to(x.device)
    return x.index_select(0, ri).index_select(1, ci)


def _t_bilinear(x, oh, ow):
    h, w = x.shape[:2]
    if (h, w) == (oh, ow):
        return x
    y0, y1, wy = _linear_weights(h, oh)
    x0, x1, wx = _linear_weights(w, ow)
    dev = x.device
    y0, y1, x0, x1 = (torch.from_numpy(a).to(dev) for a in (y0, y1, x0, x1))
    wy = torch.from_numpy(wy.astype(np.float32)).to(dev)[:, None, None]
    wx = torch.from_numpy(wx.astype(np.float32)).to(dev)[None, :, None]
    xf = x.float()
    top = xf.index_select(0, y0)
    bot = xf.index_select(0, y1)
    rows = top + (bot - top) * wy
    left = rows.index_select(1, x0)
    right = rows.index_select(1, x1)
    return left + (right - left) * wx


def _t_sharp(x, oh, ow):
    h, w = x.shape[:2]
    ky, kx = max(1, oh // h), max(1, ow // w)
    if ky > 1:
        x = x.repeat_interleave(ky, dim=0)
    if kx > 1:
        x = x.repeat_interleave(kx, dim=1)
    return _t_bilinear(x, oh, ow)


# ---------------------------------------------------------------- numpy backend
def _n_nearest(x, oh, ow):
    h, w = x.shape[:2]
    return x[_nearest_index(h, oh)][:, _nearest_index(w, ow)]


def _n_bilinear(x, oh, ow):
    h, w = x.shape[:2]
    if (h, w) == (oh, ow):
        return x
    y0, y1, wy = _linear_weights(h, oh)
    x0, x1, wx = _linear_weights(w, ow)
    xf = x.astype(np.float32)
    wy = wy.astype(np.float32)[:, None, None]
    wx = wx.astype(np.float32)[None, :, None]
    top, bot = xf[y0], xf[y1]
    rows = top + (bot - top) * wy
    left, right = rows[:, x0], rows[:, x1]
    return left + (right - left) * wx


def _n_sharp(x, oh, ow):
    h, w = x.shape[:2]
    ky, kx = max(1, oh // h), max(1, ow // w)
    if ky > 1:
        x = np.repeat(x, ky, axis=0)
    if kx > 1:
        x = np.repeat(x, kx, axis=1)
    return _n_bilinear(x, oh, ow)


def _check(output, aspect, filter):
    if output not in OUTPUTS:
        raise ValueError(f"output must be one of {OUTPUTS}")
    if aspect not in ASPECTS:
        raise ValueError(f"aspect must be one of {ASPECTS}")
    if filter not in FILTERS:
        raise ValueError(f"filter must be one of {FILTERS}")


class OutputScaler:
    """Scales restored frames to the selected output resolution.

    output: 'native' (default, unchanged), '720p', '1080p', '1440p' or '2160p'.
    aspect: '4:3' (default) or '8:7' (square pixels).
    filter: 'sharp-bilinear' (default) or 'nearest'.
    device: torch device used for the scaling ('cuda', 'cuda:0', 'cpu'); None selects CUDA when
            available. backend: 'auto' (torch, NumPy fallback), 'torch' or 'numpy'.
    """

    def __init__(self, output="native", aspect="4:3", filter="sharp-bilinear", device=None, backend="auto"):
        _check(output, aspect, filter)
        if backend not in ("auto", "torch", "numpy"):
            raise ValueError("backend must be 'auto', 'torch' or 'numpy'")
        self.output, self.aspect, self.filter = output, aspect, filter
        self.backend = backend
        self.device = None
        if torch is not None and backend != "numpy":
            self.device = torch.device(device) if device is not None else torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu")
        elif backend == "torch":
            raise RuntimeError("torch is not available")

    @property
    def enabled(self):
        return self.output != "native"

    def scale_native_tensor(self, native):
        """Scale a native-grid uint8 tensor (H, W, 3) that is already on the pipeline device.
        native is the 240x256 working grid (cropped to rows 8..231) or any other native size.
        Falls back to the NumPy path through __call__ when the torch path fails."""
        if not self.enabled:
            raise ValueError("scale_native_tensor is only used when output is not 'native'")
        h, w = native.shape[:2]
        if (h, w) == (WORKING_GRID[0], WORKING_GRID[1] // 2):
            native = native[NATIVE_ROWS[0]:NATIVE_ROWS[1]]
        if self.device is not None and native.device == self.device:
            try:
                g = output_geometry(native.shape[0], native.shape[1], self.output, self.aspect)
                return self._torch_tensor(native, g)
            except Exception:
                if self.backend == "torch":
                    raise
        return self(np.ascontiguousarray(native.cpu().numpy()))

    def geometry(self, frame):
        nat = to_native(frame)
        return output_geometry(nat.shape[0], nat.shape[1], self.output, self.aspect)

    def __call__(self, frame):
        """Scale one restored uint8 RGB frame. 'native' returns the input unchanged."""
        if not self.enabled:
            return frame
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected a uint8 RGB frame of shape (H, W, 3)")
        nat = np.ascontiguousarray(to_native(frame))
        g = output_geometry(nat.shape[0], nat.shape[1], self.output, self.aspect)
        if self.device is not None:
            try:
                return self._torch(nat, g)
            except Exception:
                if self.backend == "torch":
                    raise
        return self._numpy(nat, g)

    def _torch(self, nat, g):
        with torch.no_grad():
            return self._torch_tensor(torch.from_numpy(nat).to(self.device), g)

    def _torch_tensor(self, x, g):
        with torch.no_grad():
            fn = _t_nearest if self.filter == "nearest" else _t_sharp
            pic = fn(x, g["height"], g["width"])
            pic = pic.round().clamp(0, 255).to(torch.uint8)
            canvas = torch.zeros((g["canvas_h"], g["canvas_w"], 3), dtype=torch.uint8, device=self.device)
            canvas[g["y0"]:g["y0"] + g["height"], g["x0"]:g["x0"] + g["width"]] = pic
            return canvas.cpu().numpy()

    def _numpy(self, nat, g):
        fn = _n_nearest if self.filter == "nearest" else _n_sharp
        pic = fn(nat, g["height"], g["width"])
        if pic.dtype != np.uint8:
            pic = np.clip(np.round(pic), 0, 255).astype(np.uint8)  # round half to even, as torch.round
        canvas = np.zeros((g["canvas_h"], g["canvas_w"], 3), np.uint8)
        canvas[g["y0"]:g["y0"] + g["height"], g["x0"]:g["x0"] + g["width"]] = pic
        return canvas


def scale_output(frame, output="native", aspect="4:3", filter="sharp-bilinear", device=None, backend="auto"):
    """Python API: scale one restored frame to the selected output resolution."""
    return OutputScaler(output, aspect, filter, device, backend)(frame)
