"""Small automated test on synthetic frames (no game data needed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from lazarus import LazarusRestorer  # noqa: E402


def synthetic_frame(seed=0, shift=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((240, 512, 3), np.uint8)
    for y in range(32, 232, 16):
        for x in range(0, 512, 32):
            img[y:y + 16, x:x + 32] = rng.integers(0, 256, 3)
    img = np.roll(img, shift, axis=1)
    noise = np.random.default_rng(100 + shift).normal(0, 12, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("pipeline,scene_mode", [("plain", "scene"), ("palette", "scene"), ("palette", "window")])
def test_restore_shape_and_determinism(pipeline, scene_mode):
    model = LazarusRestorer(device="cpu", pipeline=pipeline, scene_mode=scene_mode)
    frames = [synthetic_frame(0, s) for s in (0, 2, 4)]
    out = model.restore_frames(frames)
    assert len(out) == 3
    for y in out:
        assert y.shape == (240, 512, 3) and y.dtype == np.uint8
        assert np.array_equal(y[:, 0::2], y[:, 1::2])
    again = model.restore_frames(frames)
    assert all(np.array_equal(a, b) for a, b in zip(out, again))


def test_english_weight_keys():
    from lazarus.pipeline import default_weights
    sd = torch.load(default_weights(), weights_only=True)["state_dict"]
    forbidden = ("nucleo", "ramo", "para_", "cab.", "guia", "nativa", "corpo", "adapt.")
    assert not [k for k in sd if any(f in k for f in forbidden)]
