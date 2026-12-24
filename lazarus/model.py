"""Lazarus model: fixed preprocessing + luma/chroma restoration core + luma-guided chroma filter + native 32-level head.

The network maps a captured frame (B,3,240,512) to per-channel logits (B,3,32,240,256) over the 32 native levels of
each channel on the native grid (256 columns). All parameter names are English.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Native level grids (SNES 5-bit channels expanded to 8 bits)
_K32 = torch.arange(32, dtype=torch.float32)
GRID_ROUND = torch.round(_K32 * 255 / 31)                  # round(k * 255 / 31)
GRID_BITS = _K32 * 8 + torch.floor(_K32 / 4)               # (k << 3) | (k >> 2)
GRIDS = {False: GRID_ROUND.numpy().astype(np.uint8), True: GRID_BITS.numpy().astype(np.uint8)}
# Games whose reference output uses the "bits" expansion; every other game uses "round".
GAMES_BITS_GRID = ("dkc", "draculax", "skyblazer", "sunsetriders")


def detect_bits_grid(frames_native):
    """Pick the grid that covers more pixel values of the given uint8 frames."""
    v = torch.from_numpy(np.concatenate([np.asarray(f).reshape(-1) for f in frames_native]).astype(np.int64))
    cov = lambda g: torch.isin(v, torch.from_numpy(g.astype(np.int64))).float().mean().item()
    return cov(GRIDS[True]) > cov(GRIDS[False])


# Fixed preprocessing (colour calibration in YCbCr + guided chroma filter + edge unsharp mask on luma)
YCC = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
YCC_INV = torch.linalg.inv(YCC)
LUT_LEVELS = 64


def to_ycbcr(x):
    return torch.einsum("ij,bjhw->bihw", YCC.to(x.device, x.dtype), x)


def to_rgb(z):
    return torch.einsum("ij,bjhw->bihw", YCC_INV.to(z.device, z.dtype), z)


def box_mean(x, rh, rv):
    return F.avg_pool2d(x, (2 * rv + 1, 2 * rh + 1), 1, (rv, rh), count_include_pad=False)


def guided_filter(p, guide, rh, rv, eps):
    mg, mp = box_mean(guide, rh, rv), box_mean(p, rh, rv)
    cov = box_mean(guide * p, rh, rv) - mg * mp
    var = box_mean(guide * guide, rh, rv) - mg * mg
    a = cov / (var + eps)
    b = mp - a * mg
    return box_mean(a, rh, rv) * guide + box_mean(b, rh, rv)


def gaussian_1d(sigma, radius, device):
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    g = torch.exp(-x * x / (2 * sigma * sigma))
    return g / g.sum()


_SOBEL = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8


def sobel_magnitude(y):
    kx = _SOBEL.to(y.device)
    yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(yp, kx.view(1, 1, 3, 3))
    gy = F.conv2d(yp, kx.t().contiguous().view(1, 1, 3, 3))
    return (gx * gx + gy * gy).sqrt()


class Preprocess(nn.Module):
    def __init__(self):
        super().__init__()
        self.edges = {"gf_eps": 0.0001, "gf_rh": 1, "gf_rv": 0, "sobel_lim": 0.02, "usm_k": 0.5, "usm_sigma": 0.7}
        self.register_buffer("M", torch.eye(3))
        self.register_buffer("b", torch.zeros(3))
        self.register_buffer("lut", torch.zeros(LUT_LEVELS ** 3, 3))
        self.register_buffer("lut_lab", torch.zeros(LUT_LEVELS ** 3, 3))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            z = to_ycbcr(x)
            z = torch.einsum("ij,bjhw->bihw", self.M, z) + self.b.view(1, 3, 1, 1)
            e = self.edges
            y = z[:, :1]
            z = torch.cat([y, guided_filter(z[:, 1:], y, e["gf_rh"], e["gf_rv"], e["gf_eps"])], 1)
            s = e["usm_sigma"]; r = max(1, int(round(3 * s)))
            g = gaussian_1d(s, r, x.device)
            bl = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
            bl = F.conv2d(F.pad(bl, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
            lim = e["sobel_lim"]
            m = ((sobel_magnitude(y) - lim) / max(lim, 1e-4)).clamp(0, 1)
            z = torch.cat([y + e["usm_k"] * (y - bl) * m, z[:, 1:]], 1)
            return to_rgb(z).clamp(0, 1)


def fixed_conv(m):
    c = nn.Conv2d(m.shape[1], m.shape[0], 1, bias=False)
    c.weight.data = m[:, :, None, None].clone()
    c.weight.requires_grad_(False)
    return c


def conv_stack(c_in, c, n, c_out):
    layers = [nn.Conv2d(c_in, c, 3, padding=1), nn.PReLU(c)]
    for _ in range(n - 2):
        layers += [nn.Conv2d(c, c, 3, padding=1), nn.PReLU(c)]
    layers += [nn.Conv2d(c, c_out, 3, padding=1)]
    return nn.Sequential(*layers)


class YCCore(nn.Module):
    def __init__(self, channels_y=48, layers_y=8, channels_c=16, layers_c=4, chroma_scale=4):
        super().__init__()
        m_inv = torch.linalg.inv(YCC)
        self.to_luma, self.to_chroma, self.to_rgb = fixed_conv(YCC[:1]), fixed_conv(YCC[1:]), fixed_conv(m_inv)
        self.d2, self.u2 = nn.PixelUnshuffle(2), nn.PixelShuffle(2)
        self.dc, self.uc = nn.PixelUnshuffle(chroma_scale), nn.PixelShuffle(chroma_scale)
        self.luma_branch = conv_stack(12, channels_y, layers_y, 4)
        self.chroma_branch = conv_stack(3 * chroma_scale ** 2, channels_c, layers_c, 2 * chroma_scale ** 2)


class AdapterBlock(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.d2, self.u2 = nn.PixelUnshuffle(2), nn.PixelShuffle(2)
        self.body = nn.Sequential(nn.Conv2d(24, channels, 3, padding=1), nn.PReLU(channels), nn.Conv2d(channels, 12, 3, padding=1))

    def forward(self, x, y):
        return y + self.u2(self.body(self.d2(torch.cat([x, y], 1))))


class AdaptiveCore(nn.Module):
    def __init__(self, adapter_channels=8, n_adapters=1):
        super().__init__()
        self.base = YCCore()
        self.adapters = nn.ModuleList(AdapterBlock(adapter_channels) for _ in range(n_adapters))


# Luma-guided chroma: horizontal joint bilateral filter on I/Q, guided by the output luma
M_YIQ = np.array([[0.299, 0.587, 0.114], [0.595716, -0.274453, -0.321263], [0.211456, -0.522591, 0.311135]], dtype=np.float32)


def shift_stack(t, k):
    w = t.shape[-1]
    tp = F.pad(t, (k, k, 0, 0), mode="replicate")
    return torch.stack([tp[..., j:j + w] for j in range(2 * k + 1)], 2)


def path_max(y, k):
    s = shift_stack(y, k)[:, 0]
    d = (s[:, 1:] - s[:, :-1]).abs()
    pm = [torch.zeros_like(y[:, 0])] * (2 * k + 1)
    for o in range(1, k + 1):
        pm[k + o] = torch.maximum(pm[k + o - 1], d[:, k + o - 1])
        pm[k - o] = torch.maximum(pm[k - o + 1], d[:, k - o])
    return torch.stack(pm, 1)[:, None]


class GuidedChroma(nn.Module):
    def __init__(self, k=8, channels=16, beta_init=100.0, gamma_init=20.0, distance_bias=0.15, alpha_init=0.0):
        super().__init__()
        self.k = k
        t = 2 * k + 1
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta_init)))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(gamma_init)))
        self.distance_bias = nn.Parameter(-distance_bias * torch.arange(-k, k + 1).abs().float())
        self.alpha = nn.Parameter(torch.full((2,), float(alpha_init)))
        self.nl = nn.Sequential(nn.Conv2d(5, channels, (1, t), padding=(0, k), padding_mode="replicate"), nn.PReLU(channels),
                                nn.Conv2d(channels, t, 1))

    def forward(self, z, y_in, p):
        y = z[:, :1]; k = self.k
        pm = path_max(y, k)[:, 0]
        dy = (shift_stack(y, k)[:, 0] - y).abs()
        logits = self.distance_bias.view(1, -1, 1, 1) - self.log_beta.exp() * pm - self.log_gamma.exp() * dy + self.nl(torch.cat([z, y_in, p], 1))
        w = torch.softmax(logits, 1)
        iq = z[:, 1:]
        filtered = (w[:, None] * shift_stack(iq, k)).sum(2)
        return self.alpha.view(1, 2, 1, 1) * (filtered - iq)


def column_pairs(t):
    b, c, h, w = t.shape
    return t.reshape(b, c, h, w // 2, 2).permute(0, 1, 4, 2, 3).reshape(b, 2 * c, h, w // 2)


class NativeHead(nn.Module):
    def __init__(self, channels=32, beta=2.0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(15, channels, 3, padding=1, padding_mode="replicate"), nn.PReLU(channels),
                                  nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"), nn.PReLU(channels),
                                  nn.Conv2d(channels, 96, 1))
        self.log_beta = nn.Parameter(torch.tensor(float(beta)).log())
        self.register_buffer("k", torch.arange(32, dtype=torch.float32), persistent=False)

    def forward(self, x, y):
        yn = 0.5 * (y[..., 0::2] + y[..., 1::2])
        b, _, h, wn = yn.shape
        base = -self.log_beta.exp() * (31 * yn.clamp(0, 1)[:, :, None] - self.k.view(1, 1, 32, 1, 1)) ** 2
        res = self.body(torch.cat([column_pairs(x), column_pairs(y), yn], 1)).reshape(b, 3, 32, h, wn)
        return base + res


class LazarusNet(nn.Module):
    """forward(x) -> logits (B,3,32,H,256) on the native grid. x: (B,3,H,512) float in [0,1]."""

    def __init__(self):
        super().__init__()
        self.pre = Preprocess()
        self.core = AdaptiveCore(8, 1)
        self.edge_head = nn.Conv2d(48, 4, 1)
        self.register_buffer("m_yiq", torch.from_numpy(M_YIQ)[:, :, None, None])
        self.register_buffer("m_rgb_iq", torch.from_numpy(np.linalg.inv(M_YIQ)[:, 1:].astype(np.float32))[:, :, None, None])
        self.guide = GuidedChroma()
        self.native = NativeHead()

    def preprocessed(self, x):
        return self.pre(x)

    def forward(self, x, xp=None):
        xp = self.pre(x) if xp is None else xp
        core = self.core.base
        y_in, c_in = core.to_luma(xp), core.to_chroma(xp)
        h = core.luma_branch[:-1](core.d2(xp))
        dy = core.u2(core.luma_branch[-1](h))
        dc = core.uc(core.chroma_branch(core.dc(torch.cat([c_in, y_in + dy], 1))))
        y = xp + core.to_rgb(torch.cat([dy, dc], 1))
        for a in self.core.adapters:
            y = a(xp, y)
        edges = core.u2(self.edge_head(h.detach()))
        p = torch.sigmoid(edges.detach().float())
        with torch.autocast(y.device.type, enabled=False):
            yf = y.float()
            z = F.conv2d(yf, self.m_yiq)
            y_pre = F.conv2d(xp.float(), self.m_yiq[:1])
            y = yf + F.conv2d(self.guide(z, y_pre, p), self.m_rgb_iq)
            logits = self.native(xp.float(), y.float())
        return logits


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    m = LazarusNet()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("native.k")]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
    return m.float().to(device).eval().to(memory_format=torch.channels_last)
