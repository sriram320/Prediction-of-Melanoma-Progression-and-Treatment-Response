"""Lesion-centred alignment of two real follow-up visits.

Why the production aligner fails on real visits: it matches SIFT points on the SKIN around the lesion
(ml_service/app/longitudinal/register.py). Simulated visits are warped copies of one photo, so the skin matches
perfectly. Real visits months apart differ in skin texture, hair, pen marks, lighting, zoom and device, and SIFT
finds 0-5 consistent matches (vyshnavi/results/real_followup_isic_2026-12-20).

This aligner uses the lesion itself:
  1. Crop a square around each visit's lesion outline (side = CROP_FACTOR x the lesion's equivalent diameter) from
     the ORIGINAL image and resize it to CROP px. Both crops are now in "lesion units", so zoom and device no
     longer matter.
  2. Initial rotation from the outlines' principal axes: two orientations 180 degrees apart, each as taken and
     mirrored (some devices store mirror images).
  3. Refine each guess with ECC (rigid, then affine) on the blurred lightness, weighted to the lesion and a rim.
  4. Keep the guess or refinement whose lesion interior correlates best (NCC). ok = NCC >= MIN_NCC.

What it gives: an aligned pair of crops in which internal structure can be compared pixel by pixel, and the scale
between the outlines. Size change in millimetres cannot be measured: the images carry no physical scale, so only
the change in size RELATIVE TO THE PICTURE (`area_frac`) is reported, which zoom changes confound.
"""
from dataclasses import dataclass

import cv2
import numpy as np

CROP = 256
CROP_FACTOR = 2.0
MIN_NCC = 0.5


@dataclass
class LesionCrop:
    rgb: np.ndarray       # CROP x CROP x 3 uint8
    mask: np.ndarray      # CROP x CROP uint8 0/1
    area_frac: float      # lesion area / picture area in the original image (zoom-dependent)


@dataclass
class Alignment:
    matrix: np.ndarray    # 2x3, follow-up crop -> baseline crop
    ncc: float
    ok: bool
    scale: float          # outline scale between the crops (1 = same size relative to the crop)


def crop_lesion(rgb: np.ndarray, mask_full: np.ndarray) -> LesionCrop | None:
    """rgb: original image; mask_full: lesion mask at the original resolution (0/1)."""
    ys, xs = np.nonzero(mask_full)
    if len(xs) < 30:
        return None
    cx, cy = xs.mean(), ys.mean()
    d_eq = 2 * np.sqrt(len(xs) / np.pi)
    half = max(16.0, CROP_FACTOR * d_eq / 2 * 1.0)
    src = np.float32([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]])
    dst = np.float32([[0, 0], [CROP, 0], [0, CROP]])
    m = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(rgb, m, (CROP, CROP), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
    cmask = cv2.warpAffine(mask_full.astype(np.uint8), m, (CROP, CROP), flags=cv2.INTER_NEAREST)
    return LesionCrop(crop, cmask, float(len(xs) / mask_full.size))


def _grey(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 2.0)


def _axis(mask):
    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()])
    cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
    v = np.linalg.eigh(cov)[1][:, -1]
    return c, float(np.arctan2(v[1], v[0]))


def _ncc(a, b, sel):
    if sel.sum() < 50:
        return 0.0
    x, y = a[sel] - a[sel].mean(), b[sel] - b[sel].mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else 0.0


def _candidates(base: LesionCrop, follow: LesionCrop):
    """Rotation guesses from the outlines' principal axes: 2 orientations x (as taken, mirrored). Some dermoscopes and
    viewers store mirror images, so a follow-up may be flipped relative to the baseline."""
    cb, ab = _axis(base.mask)
    flip = np.array([[-1, 0, CROP - 1], [0, 1, 0]], float)
    for mirrored in (False, True):
        fm = cv2.flip(follow.mask, 1) if mirrored else follow.mask
        cf, af = _axis(fm)
        for k in (0, 1):
            dth = ab - af + k * np.pi
            r = cv2.getRotationMatrix2D((float(cf[0]), float(cf[1])), -np.degrees(dth), 1.0)
            r[:, 2] += cb - cf
            yield (np.vstack([r, [0, 0, 1]]) @ np.vstack([flip, [0, 0, 1]]))[:2] if mirrored else r


def align(base: LesionCrop, follow: LesionCrop) -> Alignment:
    gb, gf = _grey(base.rgb), _grey(follow.rgb)
    weight = cv2.dilate(base.mask, np.ones((15, 15), np.uint8))
    inside = base.mask > 0
    best = None

    def consider(mat):
        nonlocal best
        sv = np.linalg.svd(mat[:, :2], compute_uv=False)
        if not np.all(np.isfinite(mat)) or sv.max() / max(sv.min(), 1e-6) > 1.5 or not 0.5 < sv.mean() < 2.0:
            return  # strong shear or zoom: not a plausible camera change in lesion units
        w = cv2.warpAffine(gf, mat, (CROP, CROP), borderMode=cv2.BORDER_REPLICATE)
        q = _ncc(gb, w, inside)
        if best is None or q > best.ncc:
            best = Alignment(mat, q, q >= MIN_NCC, float(np.sqrt(abs(np.linalg.det(mat[:, :2])))))

    for r in _candidates(base, follow):
        consider(r)
        for motion in (cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):
            warp = cv2.invertAffineTransform(r).astype(np.float32)  # ECC wants base -> follow
            try:
                _, warp = cv2.findTransformECC(gb, gf, warp, motion,
                                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), weight, 5)
            except cv2.error:
                continue
            consider(cv2.invertAffineTransform(warp))
    if best is None:
        return Alignment(np.array([[1, 0, 0], [0, 1, 0]], float), 0.0, False, 1.0)
    return best


def structure_change(base: LesionCrop, follow: LesionCrop, a: Alignment) -> dict:
    """Scale-free change inside the lesion after alignment: colour and pattern difference, outline overlap."""
    w = cv2.warpAffine(follow.rgb, a.matrix, (CROP, CROP), borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpAffine(follow.mask, a.matrix, (CROP, CROP), flags=cv2.INTER_NEAREST)
    lb = cv2.cvtColor(base.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lw = cv2.cvtColor(w, cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = base.mask > 0
    # remove global lighting/colour shifts: compare each picture relative to its own lesion mean
    db = lb[inside] - lb[inside].mean(0)
    dw = lw[inside] - lw[inside].mean(0)
    union = np.logical_or(base.mask, wm).sum()
    return dict(
        align_ncc=a.ncc, align_ok=float(a.ok), outline_scale=a.scale,
        pattern_change=float(np.linalg.norm(db - dw, axis=1).mean()),
        outline_iou=float(np.logical_and(base.mask, wm).sum() / max(union, 1)),
        new_area_frac=float(np.logical_and(wm > 0, base.mask == 0).sum() / max(base.mask.sum(), 1)),
        lost_area_frac=float(np.logical_and(base.mask > 0, wm == 0).sum() / max(base.mask.sum(), 1)),
    )
