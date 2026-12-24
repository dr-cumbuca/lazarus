"""Estimated palette (per scene) and palette snap with a safety threshold."""
import torch
import torch.nn.functional as F


def decode_keys(u):
    return torch.stack([u // 1024, (u // 32) % 32, u % 32], 1)


@torch.no_grad()
def color_histogram(logits_list, valid_rows_list):
    """Histogram over the 32^3 native level combinations of the per-pixel argmax colour.
    logits (3,32,H,256); valid_rows (H,) bool -> (32768,) float counts."""
    h = torch.zeros(32768, device=logits_list[0].device)
    for lg, ok in zip(logits_list, valid_rows_list):
        idx = lg.argmax(1)
        key = idx[0] * 1024 + idx[1] * 32 + idx[2]
        m = ok[:, None].expand(-1, lg.shape[-1])
        h.index_add_(0, key[m].flatten(), torch.ones_like(key[m], dtype=torch.float32).flatten())
    return h


@torch.no_grad()
def estimate_palette(hist, k=40, radius=1):
    """Local maxima (modes) of the histogram within a Chebyshev neighbourhood of the given radius, taken in
    decreasing count order, at most k colours (k <= 256). Returns (n,3) long level indices."""
    k = min(k, 256)
    size = 2 * radius + 1
    mx = F.max_pool3d(hist.view(1, 1, 32, 32, 32), size, 1, radius).flatten()
    cand = torch.nonzero((hist >= mx) & (hist > 0)).flatten()
    if len(cand) == 0:
        cand = hist.argmax()[None]
    order = cand[hist[cand].argsort(descending=True)]
    return decode_keys(order[:k])


@torch.no_grad()
def palette_snap(logits, palette):
    """logits (3,32,H,W), palette (n,3) -> (H,W,3) level indices of the palette colour with the largest sum of
    per-channel log-probabilities."""
    lp = logits.log_softmax(1)
    s = lp[0, palette[:, 0]] + lp[1, palette[:, 1]] + lp[2, palette[:, 2]]
    return palette[s.argmax(0)]


@torch.no_grad()
def snap_with_threshold(logits, palette, max_level_distance=1):
    """Palette snap, but the palette colour replaces the plain argmax only when every channel differs by at most
    max_level_distance levels (Chebyshev distance). Otherwise the plain argmax is kept."""
    am = logits.argmax(1).permute(1, 2, 0)
    pc = palette_snap(logits, palette)
    use = (pc - am).abs().max(-1).values <= max_level_distance
    return torch.where(use[..., None], pc, am)
