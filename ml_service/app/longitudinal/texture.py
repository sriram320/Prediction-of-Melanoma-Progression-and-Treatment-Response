"""NumPy versions of the scikit-image functions used by features.py (rgb2lab, GLCM, uniform LBP).

scikit-image is a large dependency whose compiled texture module is blocked by Windows Smart App Control on the
development laptop. These versions give the same numbers (checked in ml_service/tests/test_longitudinal.py against
values produced by scikit-image 0.24).
"""
import numpy as np

_XYZ = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    """rgb in 0-1, sRGB, D65 / 2 degree observer."""
    c = np.asarray(rgb, np.float64)
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = lin @ _XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def glcm(q: np.ndarray, levels: int, distances=(1, 2)) -> np.ndarray:
    """Symmetric grey-level co-occurrence counts: (levels, levels, distances, 4 angles)."""
    h, w = q.shape
    out = np.zeros((levels, levels, len(distances), 4))
    for i, d in enumerate(distances):
        for j, ang in enumerate((0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)):
            dr, dc = int(round(np.sin(ang) * d)), int(round(np.cos(ang) * d))
            a = q[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)].astype(np.int64)
            b = q[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)].astype(np.int64)
            if a.size:
                m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
                out[:, :, i, j] = m + m.T
    return out


def glcm_props(p: np.ndarray) -> dict[str, float]:
    """Contrast, homogeneity, energy and correlation, averaged over distances and angles."""
    n = p.shape[0]
    total = p.sum(axis=(0, 1), keepdims=True)
    p = p / np.where(total == 0, 1, total)
    i, j = np.mgrid[:n, :n].astype(np.float64)
    i, j = i[..., None, None], j[..., None, None]
    d2 = (i - j) ** 2
    mi, mj = (p * i).sum((0, 1)), (p * j).sum((0, 1))
    si = np.sqrt((p * (i - mi) ** 2).sum((0, 1)))
    sj = np.sqrt((p * (j - mj) ** 2).sum((0, 1)))
    cov = (p * (i - mi) * (j - mj)).sum((0, 1))
    flat = (si < 1e-15) | (sj < 1e-15)
    corr = np.where(flat, 1.0, cov / np.where(flat, 1.0, si * sj))
    return {"contrast": float((p * d2).sum((0, 1)).mean()), "homogeneity": float((p / (1 + d2)).sum((0, 1)).mean()),
            "energy": float(np.sqrt((p ** 2).sum((0, 1))).mean()), "correlation": float(corr.mean())}


def lbp_uniform(g: np.ndarray) -> np.ndarray:
    """Uniform local binary pattern, 8 neighbours at radius 1 (values 0-9), bilinear, zero outside the image."""
    g = np.asarray(g, np.float64)
    h, w = g.shape
    pad = np.pad(g, 2)
    bits = []
    for k in range(8):
        dy, dx = round(-np.sin(2 * np.pi * k / 8), 5), round(np.cos(2 * np.pi * k / 8), 5)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0

        def at(a, b):
            return pad[2 + a:2 + a + h, 2 + b:2 + b + w]

        y1, x1 = y0 + (fy > 0), x0 + (fx > 0)
        v = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1 - fx) * at(y1, x0) + fx * at(y1, x1))
        bits.append(v - g >= 0)
    s = np.stack(bits).astype(np.int64)
    changes = (s[:-1] != s[1:]).sum(0)
    return np.where(changes <= 2, s.sum(0), 9)
