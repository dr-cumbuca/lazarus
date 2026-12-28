"""Export the Lazarus network to ONNX for the Rust live engine.

The exported graph takes one uint8 RGB frame (1,240,512,3) and returns the native-level logits
(1,3,32,240,256) and the native luma (1,1,240,256) used by the aligned logit sum. The fixed preprocessing is
part of the graph.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .model import load_model
from .pipeline import default_weights
from .temporal import native_luma


class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frame):
        x = frame.permute(0, 3, 1, 2).float() / 255.0
        xp = self.model.preprocessed(x)
        logits = self.model(x, xp)
        return logits.float(), native_luma(xp.float())


def _einsum_to_conv(m):
    """Replace the 3x3 colour-matrix Einsum nodes with 1x1 convolutions, which run on every provider."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    g = m.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    for n in g.node:
        if n.op_type != "Einsum":
            continue
        w = consts[n.input[0]].astype(np.float32)
        name = n.output[0] + "_w"
        g.initializer.append(numpy_helper.from_array(w[:, :, None, None].copy(), name))
        x = n.input[1]
        n.op_type = "Conv"
        del n.input[:]
        n.input.extend([x, name])
        del n.attribute[:]
        n.attribute.append(helper.make_attribute("kernel_shape", [1, 1]))
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    return m


def export_onnx(weights=None, output=None, opset=17):
    weights = Path(weights or default_weights())
    output = Path(output or weights.with_suffix(".onnx"))
    model = load_model(weights, "cpu").to(memory_format=torch.contiguous_format).eval()
    wrapper = ExportWrapper(model).eval()
    sample = torch.randint(0, 256, (1, 240, 512, 3), dtype=torch.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(wrapper, (sample,), str(output), input_names=["frame"],
                          output_names=["logits", "luma"], opset_version=opset, dynamo=False,
                          do_constant_folding=True)
    import onnx
    m = _einsum_to_conv(onnx.load(str(output)))
    m.doc_string = "Lazarus network: uint8 RGB frame (1,240,512,3) -> logits (1,3,32,240,256), luma (1,1,240,256)"
    m.producer_name = "lazarus"
    m.graph.name = "lazarus"
    onnx.checker.check_model(m)
    onnx.save(m, str(output))
    return output




# Helper graphs for the post-network pipeline. They hold no learned weights and are embedded in the Rust binary.
H, W = 240, 256
BLOCK, SEARCH = 16, 8
PALETTE_SIZE = 40


class TemporalGraph(nn.Module):
    """One step of the aligned logit sum (lazarus/temporal.py). keep=0 starts a new scene."""

    def __init__(self):
        super().__init__()
        r = SEARCH
        tb = torch.tensor([1e-4 * (abs(dy) + abs(dx)) for dy in range(-r, r + 1) for dx in range(-r, r + 1)])
        self.register_buffer("tie_break", tb.view(1, -1, 1, 1))
        self.register_buffer("yy", torch.arange(H).view(H, 1))
        self.register_buffer("xx", torch.arange(W).view(1, W))

    def forward(self, logits, acc, luma, prev_luma, keep):
        import torch.nn.functional as F
        r, n = SEARCH, 2 * SEARCH + 1
        pp = F.pad(prev_luma, (r, r, r, r), mode="replicate")
        costs = []
        for dy in range(n):
            shifted = torch.cat([pp[..., dy:dy + H, dx:dx + W] for dx in range(n)], 1)
            costs.append(F.avg_pool2d((luma - shifted).abs(), BLOCK, BLOCK))
        k = (torch.cat(costs, 1) + self.tie_break).argmin(1)
        dy = (k // n - r).repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)[0]
        dx = (k % n - r).repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)[0]
        y, x = self.yy + dy, self.xx + dx
        ok = ((y >= 0) & (y < H) & (x >= 0) & (x < W)).float() * keep
        idx = (y.clamp(0, H - 1) * W + x.clamp(0, W - 1)).reshape(1, H * W).expand(96, H * W)
        aligned = torch.gather(acc.reshape(96, H * W), 1, idx).reshape(1, 3, 32, H, W)
        total = torch.where(ok > 0, aligned + logits, logits)
        return total, total.argmax(2).to(torch.uint8)


class PaletteGraph(nn.Module):
    """Palette snap with the safety threshold (lazarus/palette.py). Unused palette entries are masked out."""

    def forward(self, total, levels, palette, mask):
        lp = total[0].log_softmax(1)
        s = lp[0, palette[:, 0]] + lp[1, palette[:, 1]] + lp[2, palette[:, 2]] + mask.view(-1, 1, 1)
        pc = palette[s.argmax(0)].permute(2, 0, 1)
        am = levels[0].long()
        use = (pc - am).abs().max(0).values <= 1
        return torch.where(use[None], pc, am).to(torch.uint8)[None]


class CopyGraph(nn.Module):
    def forward(self, total):
        return total + 0.0


def export_helpers(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lg = torch.zeros(1, 3, 32, H, W)
    lu = torch.zeros(1, 1, H, W)
    lv = torch.zeros(1, 3, H, W, dtype=torch.uint8)
    graphs = {
        "temporal": (TemporalGraph(), (lg, lg, lu, lu, torch.ones(1)),
                     ["logits", "acc", "luma", "prev_luma", "keep"], ["total", "levels"]),
        "palette": (PaletteGraph(), (lg, lv, torch.zeros(PALETTE_SIZE, 3, dtype=torch.long), torch.zeros(PALETTE_SIZE)),
                    ["total", "levels", "palette", "mask"], ["snapped"]),
        "copy": (CopyGraph(), (lg,), ["total"], ["host"]),
    }
    import onnx
    for name, (mod, args, ins, outs) in graphs.items():
        path = folder / f"{name}.onnx"
        with torch.no_grad():
            torch.onnx.export(mod.eval(), args, str(path), input_names=ins, output_names=outs, opset_version=17,
                              dynamo=False, do_constant_folding=True)
        m = onnx.load(str(path))
        m.producer_name = "lazarus"
        m.graph.name = name
        onnx.checker.check_model(m)
        onnx.save(m, str(path))
        print(path)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lazarus.export_onnx")
    p.add_argument("--weights", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--helpers", default=None, help="write the post-network helper graphs to this folder")
    a = p.parse_args(argv)
    if a.helpers:
        export_helpers(a.helpers)
        return
    print(export_onnx(a.weights, a.output, a.opset))


if __name__ == "__main__":
    main()
