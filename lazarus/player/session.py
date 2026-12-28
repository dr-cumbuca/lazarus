"""Background playback session: owns the sources and the engine on a worker thread."""
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..io_utils import IMAGE_EXT, to_grid
from . import capture as C
from .display import Frame, ViewState, compose
from .engine import Engine, Settings


class MediaFile:
    """Random-access reader for a video file or a folder of frames."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        self.files = None
        self.cap = None
        self.pos = 0
        if self.path.is_dir():
            self.files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXT)
            if not self.files:
                raise ValueError(f"no images found in {self.path.name}")
            self.count, self.fps = len(self.files), 60.0
        else:
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise ValueError(f"cannot open video {self.path.name}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60.0
            self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def seek(self, i):
        self.pos = max(0, i)
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)

    def read(self):
        if self.files is not None:
            if self.pos >= len(self.files):
                return None
            bgr = cv2.imread(str(self.files[self.pos]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"cannot read image {self.files[self.pos].name}")
        else:
            ok, bgr = self.cap.read()
            if not ok:
                return None
        self.pos += 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        if self.cap is not None:
            self.cap.release()


def prepare(frame, resample=True):
    return to_grid(frame, resize=resample)


class Session:
    def __init__(self, settings=None, output_dir=None):
        self.initial = settings or Settings()
        self.output_dir = output_dir
        self.commands = queue.Queue()
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.latest = None
        self.view = ViewState()
        self.dirty = False
        self.playing = False
        self.speed = 1.0
        self.loop = False
        self.running = True
        self.engine = None
        self.media = None
        self.reader = None
        self.crop = None
        self.crop_auto = True
        self.resampler = C.CropResampler()
        self.meter = C.Meter()
        self.frame = None
        self.index = -1
        self.exporter = None
        self.recorder = None
        self.processed = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------------------------ UI side
    def start(self):
        self.thread.start()
        return self

    def send(self, name, *args):
        self.commands.put((name, args))

    def set_view(self, view):
        with self.lock:
            self.view = view
            self.dirty = True

    def take(self):
        with self.lock:
            item, self.latest = self.latest, None
            return item

    def stop(self, timeout=3.0):
        self.running = False
        self.thread.join(timeout)

    def _event(self, kind, value=None):
        self.events.put((kind, value))

    # ------------------------------------------------------------------ worker
    def _run(self):
        try:
            self._event("status", "Loading model...")
            self.engine = Engine(self.initial)
            self._event("ready", self.engine.weights)
        except Exception as e:  # noqa: BLE001
            self._event("error", f"Cannot load the model: {e}")
        deadline = time.perf_counter()
        while self.running:
            try:
                while True:
                    name, args = self.commands.get_nowait()
                    try:
                        getattr(self, "_cmd_" + name)(*args)
                    except Exception as e:  # noqa: BLE001
                        self._event("error", str(e))
            except queue.Empty:
                pass
            try:
                if self.engine is not None and self.reader is not None:
                    self._capture_step()
                elif self.engine is not None and self.media is not None and self.playing:
                    if self._advance():
                        deadline = max(deadline + 1 / (self.media.fps * max(0.05, self.speed)),
                                       time.perf_counter() - 0.1)
                        wait = deadline - time.perf_counter()
                        if wait > 0:
                            time.sleep(wait)
                        continue
                else:
                    deadline = time.perf_counter()
                    if self.dirty and self.frame is not None:
                        self._publish()
                    else:
                        time.sleep(0.005)
            except Exception as e:  # noqa: BLE001
                self.playing = False
                self._event("playing", False)
                self._event("error", str(e))
                if self.reader is not None:
                    self._cmd_stop_capture()
        self._shutdown()

    def _shutdown(self):
        self._cmd_stop_capture()
        self._cmd_export(None)
        if self.media is not None:
            self.media.close()

    def _publish(self):
        with self.lock:
            view, self.dirty = self.view, False
        composed = compose(self.frame, view)
        with self.lock:
            self.latest = (self.frame, composed)

    def _make_frame(self, result, raw=None):
        inp, out, final, timing = result
        s = self.engine.settings
        self.frame = Frame(inp, out, final, self.index, s.output, s.aspect, s.filter, raw,
                           self.crop if raw is not None else None, timing)
        self._publish()

    def _advance(self):
        t0 = time.perf_counter()
        rgb = self.media.read()
        if rgb is None:
            if self.loop and self.media.count > 0 and self.index >= 0:
                self.media.seek(0)
                self.engine.reset()
                rgb = self.media.read()
            if rgb is None:
                self.playing = False
                self._event("playing", False)
                return False
        self.index = self.media.pos - 1
        grid = prepare(rgb, self.engine.settings.resample)
        self._make_frame(self.engine.push(grid, (time.perf_counter() - t0) * 1000))
        if self.exporter is not None and self.playing:
            self.exporter.put(self.frame.final)
        return True

    def _capture_step(self):
        item = self.reader.get(0.02)
        if item is None:
            if not self.reader.running:
                err = self.reader.error or "capture stopped"
                self._cmd_stop_capture()
                self._event("error", err)
            elif self.dirty and self.frame is not None:
                self._publish()
            return
        raw, t_cap, seq = item
        if self.crop_auto and self.processed == 0:
            self.crop = C.default_crop(raw.shape[1], raw.shape[0])
            self._event("crop", self.crop)
        t0 = time.perf_counter()
        grid = self.resampler(raw, self.crop, self.engine.device)
        pre = (time.perf_counter() - t0) * 1000
        self.processed += 1
        self.index = seq
        self._make_frame(self.engine.push(grid, pre), raw)
        now = time.perf_counter()
        if self.processed > 3:
            self.meter.add("t", now)
            self.meter.add("latency", (now - t_cap) * 1000)
        if self.recorder is not None:
            self.recorder.put(C.side_by_side(self.frame.inp, self.frame.out))
        if self.exporter is not None:
            self.exporter.put(self.frame.final)

    # ------------------------------------------------------------------ commands
    def _need_engine(self):
        if self.engine is None:
            raise RuntimeError("the model is not loaded")

    def _cmd_open(self, path):
        self._need_engine()
        media = MediaFile(path)
        self._cmd_stop_capture()
        if self.media is not None:
            self.media.close()
        self.media = media
        self.playing = False
        self.index = -1
        self.engine.reset()
        self.engine.stats.reset()
        self._event("opened", {"path": str(media.path), "count": media.count, "fps": media.fps})
        self._advance()

    def _cmd_seek(self, i):
        if self.media is None:
            return
        i = max(0, min(int(i), max(0, self.media.count - 1)))
        if i != self.index + 1:
            self.media.seek(i)
            self.engine.reset()
        self._advance()

    def _cmd_play(self, on):
        if self.media is None:
            self._event("playing", False)
            return
        if on and self.media.count and self.index >= self.media.count - 1:
            self.media.seek(0)
            self.engine.reset()
        self.playing = bool(on)
        self._event("playing", self.playing)

    def _cmd_settings(self, s):
        if self.engine is None:
            self.engine = Engine(s)
            self._event("ready", self.engine.weights)
            return
        old = self.engine.settings
        try:
            rebuilt = self.engine.configure(s)
        except Exception:
            self._event("settings", old)
            raise
        if rebuilt:
            self.engine.stats.reset()
            self._event("ready", self.engine.weights)
            if self.media is not None and self.index >= 0:
                self.media.seek(self.index)
                self._advance()
            return
        if self.frame is not None and self.engine.last is not None and not (self.playing or self.reader):
            self._make_frame(self.engine.redecode(), self.frame.raw)

    def _cmd_capture(self, src, mode=None, simulate=None, pace=True, crop=None):
        self._need_engine()
        self._cmd_stop_capture()
        source = C.open_source(src, mode, simulate, pace)
        if self.media is not None:
            self.media.close()
            self.media = None
        self.playing = False
        self.crop_auto = crop is None
        self.crop = tuple(crop) if crop else C.default_crop(source.actual[1] or 1280, source.actual[2] or 720)
        self.processed = 0
        self.meter.reset()
        self.engine.reset()
        self.engine.stats.reset()
        self.reader = C.CaptureReader(source)
        self._event("capture", {"label": source.label, "actual": source.actual})
        self._event("crop", self.crop)

    def _cmd_stop_capture(self):
        if self.reader is None:
            return
        self._cmd_record(False)
        reader, self.reader = self.reader, None
        reader.stop()
        self._event("capture", None)

    def _cmd_crop(self, crop):
        if crop is None:
            r = self.reader.source.actual if self.reader else ("", 1280, 720, 60)
            crop = C.default_crop(r[1], r[2])
        self.crop = tuple(float(v) for v in crop)
        self.crop_auto = False
        self._event("crop", self.crop)

    def _cmd_record(self, on):
        if on and self.recorder is None:
            if self.reader is None:
                self._event("recording", None)
                raise RuntimeError("start a capture before recording")
            path = C.output_dir(self.output_dir) / f"recording_{time.strftime('%Y%m%d_%H%M%S')}_side_by_side.mp4"
            self.recorder = C.Recorder(path, self.reader.source.actual[3])
            self._event("recording", str(path))
        elif not on and self.recorder is not None:
            rec, self.recorder = self.recorder, None
            rec.close()
            self._event("recording", None)
            self._event("status", f"Saved {rec.path}")

    def _cmd_export(self, path):
        if self.exporter is not None:
            exp, self.exporter = self.exporter, None
            exp.close()
            self._event("exporting", None)
            self._event("status", f"Exported {exp.count} frames to {exp.path}")
        if path:
            fps = self.media.fps if self.media else (self.reader.source.actual[3] if self.reader else 60)
            self.exporter = C.Recorder(path, fps)
            self._event("exporting", str(path))

    def _cmd_snapshot(self, d=None):
        f = self.frame
        if f is None:
            self._event("status", "Nothing to save yet")
            return
        s = self.engine.settings
        info = {"source": self.reader.source.label if self.reader else str(self.media.path if self.media else ""),
                "frame": f.index, "weights": Path(self.engine.weights).name, "device": str(self.engine.device),
                "pipeline": s.pipeline, "output": s.output, "aspect": s.aspect, "filter": s.filter,
                "stats": self.stats()}
        path = C.save_snapshot(d or self.output_dir, f.inp, f.out, f.final, f.raw, f.crop, info)
        self._event("snapshot", path)

    def _cmd_reset_stats(self):
        if self.engine is not None:
            self.engine.stats.reset()
        self.meter.reset()
        if self.reader is not None:
            self.reader.meter.reset()
            self.reader.dropped = 0

    def stats(self):
        if self.engine is None:
            return {}
        out = {"device": str(self.engine.device), "precision": "FP16" if self.engine.restorer.amp else "FP32",
               "model": self.engine.stats.summary()}
        r = self.reader
        if r is not None:
            out["capture"] = {"source": r.source.label, "requested": r.source.requested, "actual": r.source.actual,
                              "capture_fps": r.meter.fps("t"), "inference_fps": self.meter.fps("t"),
                              "latency_ms": self.meter.mean("latency"), "latency_p95": self.meter.p95("latency"),
                              "read": r.read_count, "dropped": r.dropped, "processed": self.processed,
                              "crop": [round(v, 2) for v in self.crop], "error": r.error}
        return out
