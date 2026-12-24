"""Input/output helpers: videos and frame folders."""
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXT = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
VIDEO_EXT = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v")
GRID_H, GRID_W = 240, 512


def to_grid(frame, resize=True):
    """Bring an RGB uint8 frame to the 240x512 working grid.
    240x512: unchanged. 240x256 (native width): doubled horizontally. Anything else: area resampling when
    resize is True, otherwise an error."""
    h, w = frame.shape[:2]
    if (h, w) == (GRID_H, GRID_W):
        return frame
    if (h, w) == (GRID_H, GRID_W // 2):
        return np.repeat(frame, 2, axis=1)
    if not resize:
        raise ValueError(f"frame size {w}x{h} is not 512x240 (use --resize to resample)")
    return cv2.resize(frame, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)


class FrameSource:
    """Iterates (name, rgb_uint8) from a video file or a folder of images (sorted by file name)."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(str(path))
        self.is_video = self.path.is_file() and self.path.suffix.lower() in VIDEO_EXT
        if self.path.is_file() and not self.is_video:
            raise ValueError(f"unsupported input file: {self.path.name}")
        self.fps = None
        if self.is_video:
            cap = cv2.VideoCapture(str(self.path))
            self.fps = cap.get(cv2.CAP_PROP_FPS) or None
            cap.release()

    def __iter__(self):
        if self.is_video:
            cap = cv2.VideoCapture(str(self.path))
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                yield f"{i:06d}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                i += 1
            cap.release()
        else:
            files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXT)
            if not files:
                raise ValueError(f"no images found in {self.path}")
            for p in files:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"cannot read image {p.name}")
                yield p.stem, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_frame(path, rgb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"cannot write {path}")


class VideoWriter:
    def __init__(self, path, fps=60.0, size=(GRID_W, GRID_H)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
        if not self.w.isOpened():
            raise IOError(f"cannot open video writer for {path}")

    def write(self, rgb):
        self.w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        self.w.release()
