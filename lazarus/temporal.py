"""Temporal smoothing: causal sum of native-level logits aligned by block motion vectors, and scene cut detection."""
import numpy as np
import torch
import torch.nn.functional as F


def native_luma(xp):
    """(B,3,H,512) -> (B,1,H,256) luma on the native grid."""
    y = 0.299 * xp[:, 0:1] + 0.587 * xp[:, 1:2] + 0.114 * xp[:, 2:3]
    return 0.5 * (y[..., 0::2] + y[..., 1::2])


@torch.no_grad()
def estimate_motion(y_cur, y_prev, block=16, search=8, tau=0.02, tie_break=1e-4):
    """Exhaustive integer search +-search on native luma. Returns d (B,2,Hb,Wb) long [dy, dx]."""
    b, _, h, w = y_cur.shape
    r = search
    pp = F.pad(y_prev.float(), (r, r, r, r), mode="replicate")
    y_cur = y_cur.float()
    best = arg = None
    k = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = pp[..., r + dy:r + dy + h, r + dx:r + dx + w]
            c = F.avg_pool2d((y_cur - s).abs(), block, block, ceil_mode=True) + tie_break * (abs(dy) + abs(dx))
            if best is None:
                best, arg = c, torch.zeros_like(c, dtype=torch.long)
            else:
                m = c < best
                best = torch.where(m, c, best)
                arg = torch.where(m, torch.full_like(arg, k), arg)
            k += 1
    n = 2 * r + 1
    return torch.cat([arg // n - r, arg % n - r], 1)


def align(t, d, block, h, w):
    """t (B,C,H,W) previous; -> (aligned: out(p) = t(p + d(block of p)), valid (B,1,H,W))."""
    b, c = t.shape[:2]
    dev = t.device
    dp = d.repeat_interleave(block, 2).repeat_interleave(block, 3)[..., :h, :w]
    yy = torch.arange(h, device=dev).view(1, h, 1) + dp[:, 0]
    xx = torch.arange(w, device=dev).view(1, 1, w) + dp[:, 1]
    ok = ((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)).unsqueeze(1)
    idx = (yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)).view(b, 1, h * w).expand(b, c, h * w)
    return torch.gather(t.reshape(b, c, h * w), 2, idx).view(b, c, h, w), ok.to(t.dtype)


class AlignedLogitSum:
    """Causal sum of logits, with the accumulator aligned to the current frame by block motion vectors.
    acc_t = align(acc_{t-1}) * valid + logits_t. Call reset() at the start of each sequence."""

    def __init__(self, block=16, search=8):
        self.block, self.search = block, search
        self.acc = None
        self.prev_luma = None

    def reset(self):
        self.acc = None
        self.prev_luma = None

    @torch.no_grad()
    def step(self, logits, pre_input):
        """logits (B,3,32,H,256), pre_input (B,3,H,512) -> aligned sum (B,3,32,H,256)."""
        k = logits.shape[0]
        logits = logits.float()
        _, _, _, h, wn = logits.shape
        luma = native_luma(pre_input.float())
        if self.acc is None:
            self.acc = logits.clone()
        else:
            n = min(k, self.acc.shape[0])
            d = estimate_motion(luma[:n], self.prev_luma[:n], self.block, self.search)
            al, ok = align(self.acc[:n].reshape(n, 96, h, wn), d, self.block, h, wn)
            self.acc = al.reshape(n, 3, 32, h, wn) * ok[:, :, None] + logits[:n]
        self.prev_luma = luma
        return self.acc


def frame_difference(a, b, rows=(32, 232)):
    """Mean absolute difference between two uint8 RGB frames (H,W,3), restricted to rows [rows[0], rows[1])."""
    return float(np.abs(a[rows[0]:rows[1]].astype(np.float32) - b[rows[0]:rows[1]].astype(np.float32)).mean())


def detect_scene_cuts(frames, threshold=4.1, rows=(32, 232)):
    """frames: sequence of uint8 (H,W,3). Returns a boolean list, True where a frame starts a new scene.
    A cut is declared when the mean absolute difference to the previous frame exceeds the threshold.
    Works for still or slowly changing captures; fast scrolling raises the difference and can split a scene
    (use scene mode 'window' in that case)."""
    cuts = [True]
    for i in range(1, len(frames)):
        cuts.append(frame_difference(frames[i - 1], frames[i], rows) > threshold)
    return cuts
