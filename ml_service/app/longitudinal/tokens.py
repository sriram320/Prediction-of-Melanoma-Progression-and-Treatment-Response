"""Per-visit input of the sequence model (Week 6, Algorithm 3, lines 2-8).

For visit t: the image embedding and melanoma logit, the 29 measurements, their change since the previous visit and
since the baseline, the change per month, the embedding's cosine distance to both, and the time encodings.
Sizes are compared as log-ratios after the registration scale has put every visit into baseline pixels, so no
pixel size in mm is needed.
"""
import numpy as np

from .features import FEATURE_GROUPS, describe
from .register import plausible, reg_hybrid

FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
SIZE = FEATURE_GROUPS["Size"]
IS_SIZE = np.array([f in SIZE for f in FEATURES])
MAX_VISITS = 6  # the baseline and the five most recent visits (Week 6, section 2.2)
EMB_PCA = 32
TOKEN_DIM = EMB_PCA + 1 + int((~IS_SIZE).sum()) + 3 * len(FEATURES) + 2 + 2


def align(base_frame, base_mask, frame, mask):
    """Transform of a visit onto the baseline frame. Returns (2x3 matrix, ok, quality in [0, 1])."""
    if mask.sum() < 30 or base_mask.sum() < 30:
        return np.array([[1, 0, 0], [0, 1, 0]], float), False, 0.0
    a, info = reg_hybrid(base_frame, frame, base_mask, mask)
    ok = bool(info.get("ok")) and plausible(a)
    q = info.get("q_reg", 0.0) if info.get("stage") == "sift_skin" else max(0.0, info.get("ncc") or 0.0)
    return a, ok, float(min(1.0, max(0.0, q))) if ok else float(min(0.49, max(0.0, q)))


def measure(frame, mask, matrix):
    """The 29 measurements in the visit's own frame, sizes converted to baseline pixels with the scale of `matrix`."""
    f = describe(frame, mask) if mask.sum() > 30 else None
    if f is None:
        return None
    s = float(np.sqrt(abs(np.linalg.det(matrix[:, :2])))) if plausible(matrix) else 1.0
    f["area"] *= s ** 2
    for k in ("eq_diameter", "max_diameter", "perimeter"):
        f[k] *= s
    f["border_sharpness"] /= s
    return np.array([f[k] for k in FEATURES], np.float32)


def select_visits(n: int) -> list[int]:
    return list(range(n)) if n <= MAX_VISITS else [0, *range(n - MAX_VISITS + 1, n)]


def raw_tokens(emb, p_logit, feats, months, pca_mean, pca_components):
    """emb (T, 256), p_logit (T,), feats (T, 29), months since baseline (T,) -> (T, TOKEN_DIM), not standardised."""
    g = np.asarray(feats, np.float64).copy()
    g[:, IS_SIZE] = np.log(np.maximum(g[:, IS_SIZE], 1e-6))
    prev = np.vstack([g[:1], g[:-1]])
    months = np.asarray(months, np.float64)
    gap = np.diff(months, prepend=months[0])
    d_prev, d_base = g - prev, g - g[:1]
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    cos_prev = 1 - np.sum(e * np.vstack([e[:1], e[:-1]]), axis=1)
    cos_base = 1 - e @ e[0]
    return np.concatenate([
        (emb - pca_mean) @ pca_components.T, np.asarray(p_logit)[:, None], g[:, ~IS_SIZE], d_base, d_prev,
        d_prev / np.maximum(gap, 1)[:, None], cos_prev[:, None], cos_base[:, None],
        np.log1p(gap)[:, None], (months / 12)[:, None]], axis=1).astype(np.float32)
