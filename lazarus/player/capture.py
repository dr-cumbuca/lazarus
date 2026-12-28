"""Capture device source: V4L2 devices, simulated file sources and the calibrated crop to the working grid.

The active 256x224 picture inside a capture frame is resampled by area onto the 240x512 working grid.
Grid row 0 corresponds to native line -8, so the grid keeps 8 lines above and below the picture.
"""
import glob
import json
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - non-Linux platforms
    fcntl = None

GRID_W, GRID_H, TOP = 512, 240, 8

# Calibrated geometry of the 256x224 active area in a 1280x720 capture.
CALIBRATION = {"size": (1280, 720), "ax": 4.6963701248168945, "bx": 36.13167953491211,
               "ay": 3.137906312942505, "by": 6.224241256713867}
COLOR_FILTER = "scale={wh}in_color_matrix=bt709:in_range=tv:out_range=pc:flags={fl}accurate_rnd+full_chroma_int,format=rgb24"
COMMON_MODES = [("MJPG", 1920, 1080, 60), ("MJPG", 1280, 720, 60), ("MJPG", 1920, 1080, 30),
                ("MJPG", 1280, 720, 30), ("YUYV", 1280, 720, 10), ("YUYV", 640, 480, 30)]
DEFAULT_OUTPUT_DIR = Path.home() / "lazarus_output"


# ------------------------------------------------------------------------------------------- V4L2
def _ioc(d, nr, size):
    return (d << 30) | (size << 16) | (ord("V") << 8) | nr


VIDIOC_QUERYCAP, VIDIOC_ENUM_FMT = _ioc(2, 0, 104), _ioc(3, 2, 64)
VIDIOC_ENUM_FRAMESIZES, VIDIOC_ENUM_FRAMEINTERVALS = _ioc(3, 74, 44), _ioc(3, 75, 52)
CAP_VIDEO_CAPTURE, CAP_DEVICE_CAPS = 0x1, 0x80000000


def _str(b):
    return bytes(b).split(b"\0", 1)[0].decode(errors="replace").strip()


def _fourcc(v):
    return v.to_bytes(4, "little").decode(errors="replace").strip()


def _enum(fd, req, make, n=256):
    for i in range(n):
        b = bytearray(make(i))
        try:
            fcntl.ioctl(fd, req, b, True)
        except OSError:
            return
        yield b


def _rates(fd, pf, w, h):
    rates = set()
    for b in _enum(fd, VIDIOC_ENUM_FRAMEINTERVALS, lambda i: struct.pack("5I", i, pf, w, h, 0) + bytes(32)):
        kind, num, den = struct.unpack_from("3I", b, 16)
        if kind == 1 and num:
            rates.add(round(den / num, 2))
        else:
            n1, d1, n2, d2 = struct.unpack_from("4I", b, 20)
            fmax, fmin = (d1 / n1 if n1 else 60), (d2 / n2 if n2 else 1)
            rates |= {f for f in (60, 50, 30, 25) if fmin - 1e-3 <= f <= fmax + 1e-3}
            break
    return sorted(rates, reverse=True)


def v4l2_modes(path):
    """[(fourcc, width, height, fps)] supported by a V4L2 capture node."""
    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    modes = []
    try:
        for b in _enum(fd, VIDIOC_ENUM_FMT, lambda i: struct.pack("3I32s5I", i, 1, 0, b"", 0, 0, 0, 0, 0)):
            pf = struct.unpack_from("I", b, 44)[0]
            fcc, sizes = _fourcc(pf), []
            for s in _enum(fd, VIDIOC_ENUM_FRAMESIZES, lambda i: struct.pack("3I", i, pf, 0) + bytes(32)):
                kind = struct.unpack_from("I", s, 8)[0]
                if kind == 1:
                    sizes.append(struct.unpack_from("2I", s, 12))
                else:
                    w0, w1, _, h0, h1, _ = struct.unpack_from("6I", s, 12)
                    sizes += [(w, h) for w, h in ((1920, 1080), (1280, 720), (720, 480), (640, 480))
                              if w0 <= w <= w1 and h0 <= h <= h1]
                    break
            for w, h in sizes:
                for f in _rates(fd, pf, w, h) or [0]:
                    modes.append((fcc, int(w), int(h), f))
    finally:
        os.close(fd)
    return modes


def v4l2_info(path):
    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    try:
        b = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, b, True)
        caps, dcaps = struct.unpack_from("2I", b, 84)
        c = dcaps if caps & CAP_DEVICE_CAPS else caps
        return {"driver": _str(b[0:16]), "name": _str(b[16:48]), "bus": _str(b[48:80]),
                "capture": bool(c & CAP_VIDEO_CAPTURE)}
    finally:
        os.close(fd)


def sort_modes(modes):
    """MJPG first (high resolutions at 60 fps need compression on USB 2.0), then area and frame rate."""
    return sorted(set(modes), key=lambda m: (m[0] != "MJPG", -(m[1] * m[2]), -m[3]))


def preferred_mode(modes):
    for target in (("MJPG", 1280, 720, 60), ("MJPG", 1920, 1080, 60)):
        for m in modes:
            if m[:3] == target[:3] and abs(m[3] - target[3]) < 1:
                return m
    return modes[0] if modes else COMMON_MODES[0]


def mode_label(m):
    return f"{m[0]} {m[1]}x{m[2]}@{m[3]:g}"


def parse_mode(text):
    """'MJPG 1280x720@60' -> ('MJPG', 1280, 720, 60.0)."""
    try:
        fcc, rest = text.split()
        wh, f = rest.split("@")
        w, h = wh.lower().split("x")
        return fcc.upper(), int(w), int(h), float(f)
    except ValueError as e:
        raise ValueError(f"invalid capture mode {text!r}; expected e.g. 'MJPG 1280x720@60'") from e


def list_capture_devices():
    """Capture-capable /dev/video* nodes (metadata nodes are skipped)."""
    devices = []
    nodes = sorted(glob.glob("/dev/video*"), key=lambda p: int("".join(c for c in p if c.isdigit()) or 0))
    for d in nodes:
        sys_name = Path("/sys/class/video4linux") / Path(d).name / "name"
        name = sys_name.read_text().strip() if sys_name.exists() else Path(d).name
        e = {"device": d, "name": name, "bus": "", "modes": [], "warning": None}
        try:
            info = v4l2_info(d)
            e.update(name=info["name"] or name, bus=info["bus"])
            if not info["capture"]:
                continue
            e["modes"] = sort_modes(v4l2_modes(d))
        except (OSError, AttributeError) as ex:
            e["warning"] = f"no access ({getattr(ex, 'strerror', ex)}); common modes listed"
        if not e["modes"]:
            e["modes"] = list(COMMON_MODES)
            e["warning"] = e["warning"] or "modes not enumerated; common modes listed"
        devices.append(e)
    return devices


def print_devices():
    devices = list_capture_devices()
    if not devices:
        print("no V4L2 capture device (/dev/video*) found")
    for c in devices:
        print(f"{c['device']}: {c['name']} [{c['bus']}]" + (f"  ({c['warning']})" if c["warning"] else ""))
        for m in c["modes"]:
            print("   ", mode_label(m))
    return devices


# ------------------------------------------------------------------------------------------- crop
def default_crop(width, height):
    """(x0, x1, y0, y1) of the active 256x224 area in a capture of the given size."""
    g = CALIBRATION
    cw, ch = g["size"]
    sx, sy = width / cw, height / ch
    return (g["bx"] * sx, (g["bx"] + 256 * g["ax"]) * sx, g["by"] * sy, (g["by"] + 224 * g["ay"]) * sy)


def crop_geometry(crop):
    x0, x1, y0, y1 = crop
    return {"ax": (x1 - x0) / 256, "bx": x0, "ay": (y1 - y0) / 224, "by": y0}


def valid_crop(crop):
    return crop[1] - crop[0] >= 16 and crop[3] - crop[2] >= 16


def area_matrix(n_in, a, b, n_out):
    """Area resampling weights from the interval [a, b) of n_in samples to n_out samples."""
    s = (b - a) / n_out
    m = np.zeros((n_out, n_in), np.float32)
    for j in range(n_out):
        left, right = a + j * s, a + (j + 1) * s
        for i in range(max(0, int(np.floor(left))), min(n_in, int(np.ceil(right)))):
            m[j, i] = max(0.0, min(right, i + 1) - max(left, i))
        m[j] /= max(m[j].sum(), 1e-6)
    return m


def grid_matrices(width, height, crop):
    g = crop_geometry(crop)
    mh = area_matrix(width, g["bx"], g["bx"] + 256 * g["ax"], GRID_W)
    mv = area_matrix(height, g["by"] - TOP * g["ay"], g["by"] + (GRID_H - TOP) * g["ay"], GRID_H)
    return mh, mv


class CropResampler:
    """Capture frame (RGB uint8) -> 240x512 working grid (RGB uint8), computed on the given torch device."""

    def __init__(self):
        self.key = None

    def __call__(self, rgb, crop, device="cpu"):
        import torch
        h, w = rgb.shape[:2]
        key = (w, h, tuple(round(v, 4) for v in crop), str(device))
        if key != self.key:
            mh, mv = grid_matrices(w, h, crop)
            self.mh = torch.from_numpy(mh).to(device).t().contiguous()
            self.mv = torch.from_numpy(mv).to(device)
            self.key = key
        with torch.inference_mode():
            f = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).float()
            t = (self.mv @ f).reshape(3 * GRID_H, w) @ self.mh
            t = t.reshape(3, GRID_H, GRID_W).add_(0.5).floor_().clamp_(0, 255).byte()
            return t.permute(1, 2, 0).contiguous().cpu().numpy()


# ------------------------------------------------------------------------------------------- sources
class V4L2Source:
    def __init__(self, device, mode):
        fcc, w, h, fps = mode
        self.label = device
        index = int(device[10:]) if device.startswith("/dev/video") and device[10:].isdigit() else device
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {device} (V4L2)")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fcc.ljust(4)[:4]))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fr = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fr = fr.to_bytes(4, "little").decode(errors="replace") if fr > 0 else "?"
        self.actual = (fr, int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                       self.cap.get(cv2.CAP_PROP_FPS))
        self.requested = mode

    def read(self):
        ok, f = self.cap.read()
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        self.cap.release()


class FileSource:
    """A video file used as a simulated capture device. Loops forever."""

    def __init__(self, video, simulate=None, pace=True):
        self.video = str(video)
        if not Path(video).is_file():
            raise FileNotFoundError(str(video))
        self.use_ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
        if self.use_ffmpeg:
            pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                 "stream=width,height,r_frame_rate", "-of", "csv=p=0", self.video],
                                capture_output=True, text=True, check=True, timeout=20)
            w, h, r = pr.stdout.strip().split("\n")[0].split(",")[:3]
            n, d = (r.split("/") + ["1"])[:2]
            self.fps = float(n) / float(d or 1) or 60.0
        else:
            cap = cv2.VideoCapture(self.video)
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            cap.release()
        self.width, self.height = simulate or (int(w), int(h))
        self.pace = pace
        self.label = Path(video).name + (f" (simulated {self.width}x{self.height})" if simulate else "")
        self.filter = COLOR_FILTER.format(wh=f"{self.width}:{self.height}:" if simulate else "",
                                          fl="bilinear+" if simulate else "")
        self.actual = ("file", self.width, self.height, self.fps)
        self.requested = self.actual
        self.proc = None
        self.cap = None
        self.next = None

    def _read_ffmpeg(self):
        n = self.width * self.height * 3
        for _ in range(2):
            if self.proc is None:
                self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", self.video, "-vf", self.filter,
                                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                             stdout=subprocess.PIPE, bufsize=n * 2)
            b = bytearray(n)
            k = 0
            while k < n:
                r = self.proc.stdout.readinto(memoryview(b)[k:])
                if not r:
                    break
                k += r
            if k == n:
                return np.frombuffer(b, np.uint8).reshape(self.height, self.width, 3)
            self.close()
        return None

    def _read_cv(self):
        for _ in range(2):
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.video)
            ok, f = self.cap.read()
            if ok:
                f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                if (f.shape[1], f.shape[0]) != (self.width, self.height):
                    f = cv2.resize(f, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                return f
            self.close()
        return None

    def read(self):
        frame = self._read_ffmpeg() if self.use_ffmpeg else self._read_cv()
        if frame is not None and self.pace:
            now = time.perf_counter()
            self.next = now if self.next is None or now - self.next > 0.1 else self.next + 1 / self.fps
            if self.next > now:
                time.sleep(self.next - now)
        return frame

    def close(self):
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def open_source(src, mode=None, simulate=None, pace=True):
    src = str(src)
    if src.startswith("/dev/video"):
        if mode is None:
            mode = preferred_mode(next((c["modes"] for c in list_capture_devices() if c["device"] == src), COMMON_MODES))
        return V4L2Source(src, mode)
    return FileSource(src, simulate, pace)


class Meter:
    def __init__(self, n=600):
        self.data = {}
        self.n = n

    def add(self, k, v):
        self.data.setdefault(k, deque(maxlen=self.n)).append(v)

    def _values(self, k):
        return list(self.data.get(k, ()))

    def mean(self, k):
        v = self._values(k)
        return float(np.mean(v)) if v else 0.0

    def p95(self, k):
        v = self._values(k)
        return float(np.percentile(v, 95)) if v else 0.0

    def fps(self, k):
        t = self._values(k)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and t[-1] > t[0] else 0.0

    def reset(self):
        self.data = {}


class CaptureReader:
    """Reader thread that keeps only the newest frame; replaced frames count as dropped."""

    def __init__(self, source):
        self.source = source
        self.queue = queue.Queue(maxsize=1)
        self.meter = Meter()
        self.running = True
        self.read_count = self.dropped = self.failures = 0
        self.error = None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                f = self.source.read()
            except Exception as e:  # noqa: BLE001 - reported to the UI
                self.error = repr(e)
                f = None
            if f is None:
                self.failures += 1
                time.sleep(0.01)
                if self.failures > 300:
                    self.error = self.error or "the capture source stopped delivering frames"
                    self.running = False
                continue
            t = time.perf_counter()
            self.read_count += 1
            self.failures = 0
            self.meter.add("t", t)
            item = (f, t, self.read_count)
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(item)
                except queue.Full:
                    pass

    def get(self, timeout=0.05):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)
        self.source.close()


# ------------------------------------------------------------------------------------------- recording and snapshots
class Recorder:
    """Writes RGB frames to an MP4 on its own thread. Frames are dropped if the writer falls behind."""

    def __init__(self, path, fps):
        self.path = str(path)
        self.fps = fps or 60
        self.queue = queue.Queue(maxsize=60)
        self.writer = None
        self.size = None
        self.count = self.lost = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def put(self, img):
        try:
            self.queue.put_nowait(img)
        except queue.Full:
            self.lost += 1

    def _loop(self):
        while True:
            img = self.queue.get()
            if img is None:
                break
            if self.writer is None:
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                self.size = (img.shape[1], img.shape[0])
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), self.size)
            if (img.shape[1], img.shape[0]) != self.size:
                img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            self.writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            self.count += 1
        if self.writer is not None:
            self.writer.release()

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=5)


def side_by_side(inp, out):
    """Input and output on the working grid, stacked horizontally and doubled vertically."""
    return np.concatenate([inp, out], 1).repeat(2, 0)


def output_dir(d=None):
    d = Path(d or DEFAULT_OUTPUT_DIR).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_snapshot(d, inp, out, final=None, raw=None, crop=None, info=None):
    """Save input, restored output, side-by-side, the scaled output and the raw capture as PNG plus a JSON file."""
    d = output_dir(d)
    ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    base = d / f"snapshot_{ts}"

    def write(suffix, im):
        cv2.imwrite(f"{base}_{suffix}.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

    write("input", inp)
    write("output", out)
    write("side_by_side", side_by_side(inp, out))
    if final is not None and final.shape != out.shape:
        write("scaled", final)
    if raw is not None:
        im = np.array(raw, copy=True)
        if crop:
            cv2.rectangle(im, (int(crop[0]), int(crop[2])), (int(round(crop[1])) - 1, int(round(crop[3])) - 1),
                          (255, 220, 0), 1)
        write("capture", im)
    with open(f"{base}.json", "w") as fh:
        json.dump({"crop_x0_x1_y0_y1": crop, **(info or {})}, fh, indent=1, default=str)
    return f"{base}_side_by_side.png"
