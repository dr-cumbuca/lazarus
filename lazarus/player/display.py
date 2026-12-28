"""Composition of the picture shown in the player window.

Region coordinates are normalized on the 240x512 working grid. Every displayed panel shows the 224-line
picture (grid rows 8..231), so the mapping between screen and grid goes through that picture rectangle.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..upscale import NATIVE_ROWS, output_geometry, to_native

VIEWS = ("output", "side-by-side", "split", "difference", "capture-crop")
VIEW_LABELS = {"output": "Output", "side-by-side": "Side by side", "split": "Split",
               "difference": "Difference", "capture-crop": "Capture crop"}
FITS = ("auto", "fit", "actual")
FIT_LABELS = {"auto": "Auto", "fit": "Fit to screen", "actual": "Actual pixels"}
GRID_H, GRID_W = 240, 512
ROW0, ROW1 = NATIVE_ROWS
GAP = 6
MARK = (242, 193, 78)


@dataclass(frozen=True)
class ViewState:
    view: str = "output"
    size: tuple = (1280, 720)
    fullscreen: bool = False
    fit: str = "auto"
    split: float = 0.5
    region: tuple = None
    region_active: bool = False


@dataclass
class Frame:
    inp: np.ndarray
    out: np.ndarray
    final: np.ndarray
    index: int = 0
    output: str = "native"
    aspect: str = "4:3"
    filter: str = "sharp-bilinear"
    raw: np.ndarray = None
    crop: tuple = None
    timing: dict = field(default_factory=dict)


@dataclass
class Composed:
    image: np.ndarray
    offset: tuple  # top-left of image inside the viewport
    panels: list  # [(x, y, w, h)] picture rectangles in viewport coordinates
    labels: list  # [(x, y, text)]


def aspect_ratio(aspect):
    return 4 / 3 if aspect == "4:3" else 256 / 224


def fit_size(w, h, max_w, max_h):
    k = min(max_w / w, max_h / h)
    return max(1, int(round(w * k))), max(1, int(round(h * k)))


def resize(img, w, h, filter="sharp-bilinear"):
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    if w < iw and h < ih:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if filter == "nearest":
        return cv2.resize(img, (w, h), interpolation=getattr(cv2, "INTER_NEAREST_EXACT", cv2.INTER_NEAREST))
    kx, ky = max(1, w // iw), max(1, h // ih)
    if kx > 1 or ky > 1:
        img = cv2.resize(img, (iw * kx, ih * ky), interpolation=cv2.INTER_NEAREST)
    if (img.shape[1], img.shape[0]) == (w, h):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def input_picture(frame):
    return frame[ROW0:ROW1]


def output_picture(f):
    """The restored picture without the canvas bars."""
    if f.output == "native":
        return to_native(f.out)
    g = output_geometry(224, 256, f.output, f.aspect)
    return f.final[g["y0"]:g["y0"] + g["height"], g["x0"]:g["x0"] + g["width"]]


def difference_map(inp, out):
    d = np.abs(out.astype(np.int16) - inp.astype(np.int16)).astype(np.int32) * 4
    gray = cv2.cvtColor(np.clip(d, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)[..., ::-1]


def screen_to_grid(x, y, panel):
    px, py, pw, ph = panel
    u = min(max((x - px) / pw, 0.0), 1.0)
    v = min(max((y - py) / ph, 0.0), 1.0)
    return u, (ROW0 + v * (ROW1 - ROW0)) / GRID_H


def grid_to_screen(u, v, panel):
    px, py, pw, ph = panel
    row = min(max(v * GRID_H, ROW0), ROW1)
    return px + u * pw, py + (row - ROW0) / (ROW1 - ROW0) * ph


def normalize_region(a, b):
    r = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    return r if (r[2] - r[0]) * (r[3] - r[1]) > 1e-4 else None


def _canvas_fit(f, st):
    """Place the scaled 16:9 canvas in the viewport."""
    vw, vh = st.size
    cw, ch = f.final.shape[1], f.final.shape[0]
    mode = st.fit if st.fullscreen else "fit"
    if mode == "actual" or (mode == "auto" and cw <= vw and ch <= vh):
        w, h = cw, ch
    else:
        w, h = fit_size(cw, ch, vw, vh)
    img = resize(f.final, w, h, "nearest" if f.filter == "nearest" else "sharp-bilinear")
    ox, oy = (vw - w) // 2, (vh - h) // 2
    g = output_geometry(224, 256, f.output, f.aspect)
    sx, sy = w / cw, h / ch
    panel = (ox + g["x0"] * sx, oy + g["y0"] * sy, g["width"] * sx, g["height"] * sy)
    if w > vw or h > vh:  # actual pixels larger than the screen: crop around the centre
        x0, y0 = max(0, -ox), max(0, -oy)
        img = img[y0:y0 + vh, x0:x0 + vw]
        ox, oy = max(0, ox), max(0, oy)
    return Composed(img, (ox, oy), [panel], [])


def _crop_view(f, st):
    vw, vh = st.size
    raw = f.raw
    rh, rw = raw.shape[:2]
    w, h = fit_size(rw, rh, vw, vh)
    img = np.array(resize(raw, w, h), copy=True)
    k = w / rw
    x0, x1, y0, y1 = f.crop
    line = (y1 - y0) / 224
    cv2.rectangle(img, (int(x0 * k), int((y0 - 8 * line) * k)), (int(x1 * k), int((y1 + 8 * line) * k)),
                  (90, 200, 250), 1)
    cv2.rectangle(img, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), MARK, 2)
    ox, oy = (vw - w) // 2, (vh - h) // 2
    return Composed(img, (ox, oy), [], [(ox + 10, oy + 10, "Capture  |  yellow: active 256x224 area  |  blue: 240-line grid")])


def compose(f, st):
    vw, vh = max(16, st.size[0]), max(16, st.size[1])
    st = ViewState(**{**st.__dict__, "size": (vw, vh)})
    view = "output" if st.fullscreen else st.view
    if view == "capture-crop" and f.raw is not None and f.crop is not None:
        return _crop_view(f, st)
    if view == "capture-crop":
        view = "side-by-side"
    if view == "output" and f.output != "native":
        c = _canvas_fit(f, st)
        return _mark(c, st)

    ratio = aspect_ratio(f.aspect)
    out_pic = output_picture(f)
    in_pic = input_picture(f.inp)
    if view == "output":
        sources, names = [out_pic], []
    elif view == "side-by-side":
        sources, names = [in_pic, out_pic], ["Input", "Output"]
    elif view == "difference":
        sources, names = [in_pic, out_pic, difference_map(f.inp, f.out)[ROW0:ROW1]], ["Input", "Output", "Difference x4"]
    else:
        sources, names = [None], []
    n = len(sources)
    avail_w = max(1, (vw - GAP * (n - 1)) // n)
    if view == "output" and st.fullscreen and st.fit == "actual":
        ph = 224 * 2
        pw = int(round(ph * ratio))
    else:
        pw, ph = fit_size(224 * ratio, 224, avail_w, vh)
    if view == "split":
        a = resize(in_pic, pw, ph, f.filter)
        b = resize(out_pic, pw, ph, f.filter)
        cut = int(round(min(max(st.split, 0.0), 1.0) * pw))
        img = a.copy()
        img[:, :cut] = b[:, :cut]
        if 0 < cut < pw:
            img[:, max(0, cut - 1):cut + 1] = MARK
        tiles = [img]
    else:
        tiles = [resize(s, pw, ph, f.filter) for s in sources]
    total_w = pw * n + GAP * (n - 1)
    if n == 1:
        img = tiles[0]
    else:
        img = np.zeros((ph, total_w, 3), np.uint8)
        for i, t in enumerate(tiles):
            img[:, i * (pw + GAP):i * (pw + GAP) + pw] = t
    ox, oy = (vw - total_w) // 2, (vh - ph) // 2
    panels = [(ox + i * (pw + GAP), oy, pw, ph) for i in range(n)]
    labels = [(p[0] + 10, p[1] + 10, name) for p, name in zip(panels, names)]
    if view == "split":
        labels = [(ox + 10, oy + 10, "Output"), (ox + pw - 60, oy + 10, "Input")]
    if view == "output" and st.fullscreen and (pw > vw or ph > vh):
        x0, y0 = max(0, -ox), max(0, -oy)
        img = img[y0:y0 + vh, x0:x0 + vw]
        ox, oy = max(0, ox), max(0, oy)
    return _mark(Composed(img, (ox, oy), panels, labels), st)


def _mark(c, st):
    if not st.region or st.fullscreen:
        return c
    img = np.array(c.image, copy=True)
    color = MARK if st.region_active else (130, 130, 130)
    ox, oy = c.offset
    for p in c.panels:
        x0, y0 = grid_to_screen(st.region[0], st.region[1], p)
        x1, y1 = grid_to_screen(st.region[2], st.region[3], p)
        cv2.rectangle(img, (int(x0 - ox), int(y0 - oy)), (int(x1 - ox) - 1, int(y1 - oy) - 1), color, 2)
    c.image = img
    return c
