"""Tests of the non-GUI parts of the Lazarus player (synthetic frames only)."""
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from lazarus import LazarusRestorer  # noqa: E402
from lazarus.player import capture as C  # noqa: E402
from lazarus.player.cli import build_parser, make_test_video, settings_from  # noqa: E402
from lazarus.player.display import (VIEWS, Frame, ViewState, compose, grid_to_screen,  # noqa: E402
                                    normalize_region, screen_to_grid)
from lazarus.player.engine import Engine, Settings, Stats, apply_region, region_pixels  # noqa: E402
from lazarus.player.session import MediaFile, Session  # noqa: E402
from lazarus.upscale import scale_output  # noqa: E402
from test_synthetic import synthetic_frame  # noqa: E402


@pytest.fixture(scope="module")
def restorer():
    return LazarusRestorer(device="cpu")


def make_frame(output="native", aspect="4:3", raw=None):
    inp = synthetic_frame(0)
    out = np.repeat(inp[:, 0::2], 2, axis=1)
    final = scale_output(out, output, aspect, "nearest", backend="numpy")
    return Frame(inp, out, final, 0, output, aspect, "nearest", raw,
                 C.default_crop(raw.shape[1], raw.shape[0]) if raw is not None else None)


@pytest.mark.parametrize("pipeline,mode", [("plain", "scene"), ("palette", "window")])
def test_engine_matches_batch_pipeline(restorer, pipeline, mode):
    frames = [synthetic_frame(0, s) for s in (0, 2, 4)]
    expected = restorer.restore_frames(frames, pipeline=pipeline, scene_mode=mode)
    eng = Engine(Settings(pipeline=pipeline, scene_mode=mode, device="cpu"), restorer=restorer)
    got = [eng.push(f)[1] for f in frames]
    assert all(np.array_equal(a, b) for a, b in zip(got, expected))


def test_engine_redecode_and_scaling(restorer):
    eng = Engine(Settings(device="cpu"), restorer=restorer)
    _, out, final, _ = eng.push(synthetic_frame(1))
    assert final.shape == (240, 512, 3)
    assert not eng.configure(eng.settings.but(output="720p", aspect="8:7", filter="nearest"))
    _, out2, final2, _ = eng.redecode()
    assert np.array_equal(out, out2)
    assert np.array_equal(final2, scale_output(out, "720p", "8:7", "nearest", device="cpu"))
    eng.configure(eng.settings.but(pipeline="palette", scene_mode="scene"))
    assert eng.redecode()[1].shape == (240, 512, 3)


def test_region():
    inp = np.zeros((240, 512, 3), np.uint8)
    out = np.full_like(inp, 200)
    mixed = apply_region(inp, out, (0.25, 0.25, 0.5, 0.5))
    x0, y0, x1, y1 = region_pixels((0.25, 0.25, 0.5, 0.5))
    assert (x0, y0, x1, y1) == (128, 60, 256, 120)
    assert mixed[y0:y1, x0:x1].min() == 200 and mixed.sum() == 200 * 3 * 128 * 60
    assert region_pixels((0.0, 0.0, 1.0, 1.0)) == (0, 0, 512, 240)
    assert normalize_region((0.1, 0.1), (0.1, 0.1)) is None


def test_screen_grid_mapping():
    panel = (100, 50, 400, 300)
    u, v = screen_to_grid(300, 200, panel)
    assert u == pytest.approx(0.5) and v == pytest.approx(0.5)
    assert grid_to_screen(u, v, panel) == pytest.approx((300, 200))


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("output", ["native", "720p"])
def test_compose_views(view, output):
    raw = np.zeros((360, 640, 3), np.uint8)
    c = compose(make_frame(output, raw=raw), ViewState(view=view, size=(1000, 600), region=(0.2, 0.2, 0.6, 0.6)))
    h, w = c.image.shape[:2]
    assert w <= 1000 and h <= 600 and c.image.dtype == np.uint8
    expected = {"output": 1, "side-by-side": 2, "split": 1, "difference": 3, "capture-crop": 0}[view]
    assert len(c.panels) == expected


def test_fullscreen_shows_output_at_actual_size():
    f = make_frame("720p")
    c = compose(f, ViewState(view="side-by-side", size=(1920, 1080), fullscreen=True))
    assert c.image.shape == (720, 1280, 3) and c.offset == (320, 180) and len(c.panels) == 1
    c = compose(f, ViewState(size=(1920, 1080), fullscreen=True, fit="fit"))
    assert c.image.shape == (1080, 1920, 3)
    c = compose(f, ViewState(size=(640, 360), fullscreen=True, fit="actual"))
    assert c.image.shape == (360, 640, 3)
    c = compose(make_frame(), ViewState(size=(1920, 1080), fullscreen=True))
    assert c.image.shape == (1080, 1440, 3)


def test_capture_helpers():
    assert C.parse_mode("MJPG 1280x720@60") == ("MJPG", 1280, 720, 60.0)
    assert C.mode_label(("MJPG", 1280, 720, 60.0)) == "MJPG 1280x720@60"
    with pytest.raises(ValueError):
        C.parse_mode("nonsense")
    assert C.preferred_mode(C.COMMON_MODES) == ("MJPG", 1280, 720, 60)
    crop = C.default_crop(1280, 720)
    assert C.valid_crop(crop) and not C.valid_crop((0, 4, 0, 4))
    m = C.area_matrix(100, 10, 90, 40)
    assert np.allclose(m.sum(1), 1)
    raw = np.full((720, 1280, 3), 77, np.uint8)
    grid = C.CropResampler()(raw, crop, "cpu")
    assert grid.shape == (240, 512, 3) and grid[120, 256, 0] == 77


def test_snapshot_and_stats(tmp_path):
    f = make_frame("720p")
    path = C.save_snapshot(tmp_path, f.inp, f.out, f.final, info={"source": "test"})
    assert path.endswith("_side_by_side.png")
    assert len(list(tmp_path.glob("*.png"))) == 4 and len(list(tmp_path.glob("*.json"))) == 1
    s = Stats()
    assert s.summary() is None
    s.add(10, 1, 1, 0)
    assert s.summary()["model_fps"] == pytest.approx(100)


def test_cli_options():
    a = build_parser().parse_args(["clip.mp4", "--output", "1080p", "--aspect", "8:7", "--filter", "nearest",
                                   "--pipeline", "palette", "--capture"])
    s = settings_from(a)
    assert (s.output, s.aspect, s.filter, s.pipeline) == ("1080p", "8:7", "nearest", "palette")
    assert a.capture == "auto" and a.path == "clip.mp4"


def test_lazarus_subcommand(tmp_path):
    from lazarus.cli import main
    path = tmp_path / "t.mp4"
    assert main(["player", "--make-test", str(path)]) == 0
    media = MediaFile(path)
    assert media.count == 120 and media.read().shape == (240, 512, 3)
    media.seek(10)
    media.read()
    assert media.pos == 11
    media.close()


def _wait(ses, kind, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        k, v = ses.events.get(timeout=timeout)
        if k == "error":
            raise AssertionError(v)
        if k == kind:
            return v
    raise AssertionError(kind)


def test_session_playback_and_capture(tmp_path):
    path = make_test_video(tmp_path / "t.mp4", n=8)
    ses = Session(Settings(device="cpu"), tmp_path).start()
    try:
        ses.send("open", path)
        assert _wait(ses, "opened")["count"] == 8
        ses.send("seek", 3)
        end = time.time() + 60
        while (ses.frame is None or ses.frame.index != 3) and time.time() < end:
            time.sleep(0.05)
        assert ses.frame.index == 3
        ses.send("snapshot")
        assert _wait(ses, "snapshot")
        ses.send("capture", path, None, (640, 360), False, None)
        assert _wait(ses, "capture")["actual"][1:3] == (640, 360)
        end = time.time() + 60
        while ses.processed < 2 and time.time() < end:
            time.sleep(0.05)
        assert ses.processed >= 2 and ses.frame.raw is not None
    finally:
        ses.stop()
