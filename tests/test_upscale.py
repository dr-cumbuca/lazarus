"""Tests of the output scaling stage (synthetic frames, no game data needed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from lazarus import LazarusRestorer  # noqa: E402
from lazarus.upscale import OutputScaler, output_geometry, scale_output, to_native  # noqa: E402
from test_synthetic import synthetic_frame  # noqa: E402

TARGETS = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "2160p": (3840, 2160)}
VERTICAL = {"720p": 3, "1080p": 4, "1440p": 6, "2160p": 9}
BACKENDS = ["numpy", "cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def restored_like_frame(seed=0):
    """A 240x512 frame with the layout of a pipeline output: black bars on rows 0..7 and 232..239,
    picture on rows 8..231, every native pixel doubled horizontally."""
    rng = np.random.default_rng(seed)
    native = rng.integers(0, 256, (224, 256, 3)).astype(np.uint8)
    native[40:80, 30:90] = 255
    native[150:160, :] = 0
    frame = np.zeros((240, 512, 3), np.uint8)
    frame[8:232] = np.repeat(native, 2, axis=1)
    return frame, native


def scaler(output, aspect, filter, backend):
    if backend == "numpy":
        return OutputScaler(output, aspect, filter, backend="numpy")
    return OutputScaler(output, aspect, filter, device=backend, backend="torch")


@pytest.mark.parametrize("output", list(TARGETS))
@pytest.mark.parametrize("aspect", ["4:3", "8:7"])
@pytest.mark.parametrize("filter", ["nearest", "sharp-bilinear"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_output_dimensions_range_and_bars(output, aspect, filter, backend):
    frame, native = restored_like_frame()
    y = scaler(output, aspect, filter, backend)(frame)
    w, h = TARGETS[output]
    assert y.shape == (h, w, 3) and y.dtype == np.uint8
    assert y.min() >= 0 and y.max() <= 255
    g = output_geometry(224, 256, output, aspect)
    s = VERTICAL[output]
    assert g["scale"] == s and g["height"] == 224 * s
    if aspect == "8:7":
        assert g["width"] == 256 * s
    else:
        assert g["width"] == int(np.floor(224 * s * 4 / 3 + 0.5))
    bars = np.ones((h, w), bool)
    bars[g["y0"]:g["y0"] + g["height"], g["x0"]:g["x0"] + g["width"]] = False
    assert not y[bars].any()
    assert g["y0"] == (h - g["height"]) // 2 and g["x0"] == (w - g["width"]) // 2


def test_expected_picture_sizes():
    expected = {
        ("720p", "4:3"): (896, 672), ("720p", "8:7"): (768, 672),
        ("1080p", "4:3"): (1195, 896), ("1080p", "8:7"): (1024, 896),
        ("1440p", "4:3"): (1792, 1344), ("1440p", "8:7"): (1536, 1344),
        ("2160p", "4:3"): (2688, 2016), ("2160p", "8:7"): (2304, 2016),
    }
    for (output, aspect), (w, h) in expected.items():
        g = output_geometry(224, 256, output, aspect)
        assert (g["width"], g["height"]) == (w, h)


def test_native_extraction():
    frame, native = restored_like_frame()
    assert np.array_equal(to_native(frame), native)
    assert np.array_equal(to_native(frame[:, 0::2]), native)
    other = np.zeros((239, 256, 3), np.uint8)
    assert to_native(other) is other


@pytest.mark.parametrize("height", [239, 448])
@pytest.mark.parametrize("output", list(TARGETS))
def test_other_native_heights(height, output):
    rng = np.random.default_rng(height)
    native = rng.integers(0, 256, (height, 256, 3)).astype(np.uint8)
    for aspect in ("4:3", "8:7"):
        for filter in ("nearest", "sharp-bilinear"):
            y = scale_output(native, output, aspect, filter)
            w, h = TARGETS[output]
            assert y.shape == (h, w, 3)
            g = output_geometry(height, 256, output, aspect)
            assert g["scale"] == h // height and g["height"] == height * (h // height)


@pytest.mark.parametrize("output,s", list(VERTICAL.items()))
@pytest.mark.parametrize("backend", BACKENDS)
def test_nearest_square_pixels_round_trip(output, s, backend):
    frame, native = restored_like_frame(3)
    sc = scaler(output, "8:7", "nearest", backend)
    y = sc(frame)
    g = sc.geometry(frame)
    pic = y[g["y0"]:g["y0"] + g["height"], g["x0"]:g["x0"] + g["width"]]
    assert pic.shape[:2] == (224 * s, 256 * s)
    assert np.array_equal(pic[::s, ::s], native)
    # every s x s block is constant
    blocks = pic.reshape(224, s, 256, s, 3)
    assert np.array_equal(blocks, np.broadcast_to(blocks[:, :1, :, :1], blocks.shape))


@pytest.mark.parametrize("backend", BACKENDS[1:] or ["cpu"])
def test_backends_agree(backend):
    frame, _ = restored_like_frame(5)
    for output in TARGETS:
        for aspect in ("4:3", "8:7"):
            for filter in ("nearest", "sharp-bilinear"):
                a = scaler(output, aspect, filter, backend)(frame)
                b = scaler(output, aspect, filter, "numpy")(frame)
                assert np.array_equal(a, b)


def test_invalid_options():
    for kw in (dict(output="4k"), dict(aspect="16:9"), dict(filter="bicubic")):
        with pytest.raises(ValueError):
            OutputScaler(**kw)


@pytest.mark.parametrize("pipeline,scene_mode", [("plain", "scene"), ("palette", "scene"), ("palette", "window")])
def test_native_output_is_unchanged_and_scaled_outputs_match_scaler(pipeline, scene_mode):
    frames = [synthetic_frame(0, s) for s in (0, 2, 4)]
    base = LazarusRestorer(pipeline=pipeline, scene_mode=scene_mode).restore_frames(frames)
    same = LazarusRestorer(pipeline=pipeline, scene_mode=scene_mode, output="native", aspect="8:7",
                           filter="nearest").restore_frames(frames)
    assert all(np.array_equal(a, b) for a, b in zip(base, same))
    assert all(y.shape == (240, 512, 3) for y in base)
    for output, (w, h) in TARGETS.items():
        for pl in ("plain", "palette"):
            model = LazarusRestorer(pipeline=pl, scene_mode=scene_mode, output=output)
            out = model.restore_frames(frames)
            ref = LazarusRestorer(pipeline=pl, scene_mode=scene_mode).restore_frames(frames)
            for y, r in zip(out, ref):
                assert y.shape == (h, w, 3) and y.dtype == np.uint8
                assert np.array_equal(y, scale_output(r, output, "4:3", "sharp-bilinear", device=model.device))
