import mmap

import numpy as np
import pytest

from lazarus import live_worker as W


def _ring():
    buf = mmap.mmap(-1, W.TOTAL)
    import struct
    struct.pack_into("<II", buf, 0, W.MAGIC, W.VERSION)
    return W.Ring(buf)


def test_settings_validation():
    s = W.Settings().updated({"pipeline": "palette", "window": 0, "region": [0, 0, 0.5, 0.5], "unknown": 1})
    assert s.pipeline == "palette" and s.window == 1 and s.region == (0.0, 0.0, 0.5, 0.5)
    with pytest.raises(ValueError):
        s.updated({"output": "8k"})


def test_region_keeps_input_outside():
    a = np.zeros((240, 512, 3), np.uint8)
    b = np.full_like(a, 9)
    out = W.apply_region(a, b, (0.25, 0.25, 0.5, 0.5))
    assert out[90, 200, 0] == 9 and out[10, 10, 0] == 0


def test_ring_roundtrip():
    import struct
    ring = _ring()
    seq = 1
    base = W.IN_BASE + (seq % W.IN_SLOTS) * W.IN_STRIDE
    struct.pack_into("<QQQIf", ring.buf, base, seq, 7, 123, 2, 0.5)
    ring.buf[base + W.IN_HEAD:base + W.IN_HEAD + W.IN_BYTES] = bytes([5]) * W.IN_BYTES
    ring.set_u64(W.OFF_IN_SEQ, seq)
    got, frame, meta = ring.take_input(0)
    assert got == 1 and frame[0, 0, 0] == 5 and meta["frame_id"] == 7
    assert ring.take_input(1) is None
    ring.publish(meta, (frame, frame, (1.0, 2.0, 3.0, 0.0)), W.Settings(output="1080p"))
    ob = W.OUT_BASE + W.OUT_STRIDE
    assert ring.u64(W.OFF_OUT_SEQ) == 1 and ring.u64(ob) == 1
    assert struct.unpack_from("<I", ring.buf, ob + 32)[0] == 2
    assert bytes(ring.buf[ob + W.OUT_HEAD:ob + W.OUT_HEAD + 4]) == bytes([5, 5, 5, 255])


def test_stream_matches_batch_plain():
    from lazarus.pipeline import LazarusRestorer
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (240, 512, 3), dtype=np.uint8)
    frames = [np.roll(base, 2 * i, axis=1) for i in range(3)]
    eng = W.StreamEngine(W.Settings(temporal=True))
    live = [eng.push(f)[1] for f in frames]
    ref = LazarusRestorer(pipeline="plain").restore_frames(frames)
    for a, b in zip(live, ref):
        assert (a != b).mean() < 0.01


def test_stream_is_per_frame_by_default():
    from lazarus.pipeline import LazarusRestorer
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (240, 512, 3), dtype=np.uint8)
    moved = base.copy()
    moved[100:120, 100:140] = 255
    frames = [base, moved]
    eng = W.StreamEngine(W.Settings())
    live = [eng.push(f)[1] for f in frames]
    ref = LazarusRestorer(pipeline="plain").restore_frames(frames, cuts=[True, True])
    for a, b in zip(live, ref):
        assert (a != b).mean() < 0.01
