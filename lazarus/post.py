"""Optional output filter (native grid + bilateral smoothing outside edges + quantization), off by default.

Tensors are float RGB (B,3,H,W) in [0,1] on the 240x512 grid."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GRIDS


def native_grid(y, factor=2):
    b, c, h, w = y.shape
    return y.reshape(b, c, h, w // factor, factor).mean(-1)


def sobel_edge_map(y, limit=0.25):
    luma = (0.299 * y[:, :1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:]).clamp(0, 1)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=y.device).view(1, 1, 3, 3) / 4
    lp = F.pad(luma, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(lp, kx), F.conv2d(lp, kx.transpose(2, 3))
    return ((gx * gx + gy * gy).sqrt() / limit).clamp(0, 1)


def bilateral_flat(y, edge, radius=2, sigma_space=1.5, sigma_range=0.03):
    b, c, h, w = y.shape; k = 2 * radius + 1
    u = F.unfold(F.pad(y, (radius,) * 4, mode="replicate"), k).view(b, c, k * k, h, w)
    d = torch.arange(-radius, radius + 1, device=y.device, dtype=torch.float32)
    ws = torch.exp(-(d[:, None] ** 2 + d[None] ** 2) / (2 * sigma_space ** 2)).flatten().view(1, k * k, 1, 1)
    wr = torch.exp(-((u - y[:, :, None]) ** 2).sum(1) / (2 * sigma_range ** 2))
    wt = ws * wr
    out = (u * wt[:, None]).sum(2) / wt.sum(1, keepdim=True)
    e = F.max_pool2d(edge, 3, 1, 1)
    return (1 - e) * out + e * y


def quantize(y, bits_grid):
    g = torch.from_numpy(GRIDS[bool(bits_grid)].astype(np.float32)).to(y.device)
    v = (y.clamp(0, 1) * 255).contiguous()
    i = torch.bucketize(v.clamp(0, 255), g).clamp(1, 31)
    lo, hi = g[i - 1], g[i]
    return torch.where((v - lo) <= (hi - v), lo, hi) / 255


class PostProcessing(nn.Module):
    """native grid -> bilateral smoothing outside edges -> quantization -> back to 512 columns."""

    def __init__(self, grid=True, bilateral=True, quantize_=True, **_ignored):
        super().__init__()
        self.grid, self.bilateral, self.quantize = grid, bilateral, quantize_

    @torch.no_grad()
    def forward(self, y, bits_grid=False):
        y = y.float().clamp(0, 1)
        if self.grid:
            y = native_grid(y, 2)
        if self.bilateral:
            y = bilateral_flat(y, sobel_edge_map(y)).clamp(0, 1)
        if self.quantize:
            y = quantize(y, bits_grid)
        if self.grid:
            y = y.repeat_interleave(2, -1)
        return y
