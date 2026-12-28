"""The ONNX model shipped for the Rust engine matches the PyTorch network."""
from pathlib import Path

import numpy as np
import pytest
import torch

ort = pytest.importorskip("onnxruntime")

from lazarus.export_onnx import ExportWrapper  # noqa: E402
from lazarus.model import load_model  # noqa: E402
from lazarus.pipeline import default_weights  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_onnx_matches_pytorch():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (1, 240, 512, 3), dtype=np.uint8)
    model = ExportWrapper(load_model(default_weights(), "cpu")).eval()
    with torch.no_grad():
        logits, luma = (t.numpy() for t in model(torch.from_numpy(frame)))
    s = ort.InferenceSession(str(ROOT / "weights" / "lazarus_v1.0.onnx"), providers=["CPUExecutionProvider"])
    o_logits, o_luma = s.run(["logits", "luma"], {"frame": frame})
    assert o_logits.shape == (1, 3, 32, 240, 256)
    assert np.abs(o_luma - luma).max() < 1e-4
    assert (o_logits.argmax(2) == logits.argmax(2)).mean() > 0.999


def test_helper_graphs_load():
    for name in ("temporal", "palette", "copy"):
        ort.InferenceSession(str(ROOT / "live" / "graphs" / f"{name}.onnx"), providers=["CPUExecutionProvider"])
