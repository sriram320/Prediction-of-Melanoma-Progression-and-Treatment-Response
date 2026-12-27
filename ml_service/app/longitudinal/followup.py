"""Model v3 (training/v3/PROTOCOL.md): lesion-centred alignment, change features, checks and decision.

The alignment is Vyshnavi's vyshnavi/real_followup/align.py and lesion_features() is hers from real_followup/train.py. Both
are copied unchanged, because the ml-service image only holds this folder; tests/test_followup.py compares them with the
originals. Every number (checks, disagreement limit, conformal quantiles, cut-offs) comes from the frozen file.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import tabular

FROZEN, FROZEN_SHA256 = "frozen.json", "e098b4344f62a40673c3760e89c81f0aec64cc2c43c3e3ab4811d8fb107c2b55"
SCALE_FREE = ["asymmetry", "compactness", "radial_cv", "solidity", "colour_heterogeneity", "n_colours", "dark_frac",
              "blue_gray_frac", "dE_skin", "L_std", "glcm_contrast", "lbp_entropy"]
CHANGE = ["pattern_change", "outline_iou", "new_area_frac", "lost_area_frac", "align_ncc", "align_ok"]

# ------------------------------------------------------------------ alignment: vyshnavi/real_followup/align.py, unchanged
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


# ------------------------------------------------------------------ features: vyshnavi/real_followup/train.py, unchanged
def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def lesion_features(rec) -> dict | None:
    vs = [v for v in rec["visits"] if v.get("found")]
    if len(vs) < 2:
        return None
    first, last = vs[0], vs[-1]
    years = max((last["day"] - first["day"]) / 365.25, 1 / 12)
    p = np.array([v["p_mel"] for v in vs])
    e0, e1 = first["emb"] / np.linalg.norm(first["emb"]), last["emb"] / np.linalg.norm(last["emb"])
    f = dict(p_last=p[-1], p_max=p.max(), p_first=p[0], logit_change_per_year=(logit(p[-1]) - logit(p[0])) / years,
             emb_distance=float(1 - e0 @ e1), months=years * 12, n_visits=len(vs),
             log_area_frac_change=float(np.log(last["area_frac"] / first["area_frac"])),
             sharpness_last=last["sharpness"], glare_last=last["glare"], ood_last=last["ood"])
    ch = last.get("change_base") or {}
    for k in CHANGE:
        f[f"chg_{k}"] = ch.get(k, np.nan)
    prev = [v["change_prev"]["pattern_change"] for v in vs[1:] if v.get("change_prev")]
    f["chg_pattern_max_step"] = max(prev) if prev else np.nan
    for k in SCALE_FREE:
        a, b = first["feats"][k], last["feats"][k]
        f[f"d_{k}"], f[f"last_{k}"] = b - a, b
    return f


# ------------------------------------------------------------------ checks and decision
def crop_matrix(mask_full: np.ndarray) -> np.ndarray:
    """3x3, picture pixels -> crop pixels: the transform crop_lesion() uses."""
    ys, xs = np.nonzero(mask_full)
    cx, cy = xs.mean(), ys.mean()
    half = max(16.0, CROP_FACTOR * 2 * np.sqrt(len(xs) / np.pi) / 2)
    k = CROP / (2 * half)
    return np.array([[k, 0, -k * (cx - half)], [0, k, -k * (cy - half)], [0, 0, 1]])


def image_reasons(visit: dict, lim: dict) -> list[str]:
    """The frozen checks on one visit (training/v3/features.py, image_reasons), on the 8-view analysis."""
    out = []
    if visit["sharpness8"] < lim["sharpness_min"] or visit["glare8"] > lim["glare_max"]:
        out.append("low_image_quality")
    if visit["ood8"] > lim["tau_ood"]:
        out.append("out_of_distribution")
    if not visit["found"] or visit["mask_area8"] < lim["mask_area_min"] or visit["mask_conf8"] < lim["mask_confidence_min"]:
        out.append("segmentation_low_confidence")  # no lesion found, or an outline the 8 views do not agree on
    return out


@dataclass
class Decision:
    risk: float
    disagreement: float      # share of the uncertainty that comes from the members disagreeing, 0-1
    category: str            # by the cut-offs alone; the caller withholds it when there is any reason
    reasons: list[str]


class FollowupModel:
    def __init__(self, folder: Path):
        folder = Path(folder)
        data = (folder / FROZEN).read_bytes()
        if hashlib.sha256(data).hexdigest() != FROZEN_SHA256:
            raise RuntimeError(f"{FROZEN} is not the frozen v3 file (wrong checksum)")
        self.meta = json.loads(data)
        parts = []
        for m in (*self.meta["stage1"]["members"], self.meta["stage2"]):
            data = (folder / m["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != m["sha256"]:
                raise RuntimeError(f"{m['file']} does not match the frozen v3 model (wrong checksum)")
            parts.append(json.loads(data))
        *self.members, self.stage2 = parts
        assert self.meta["disagreement"]["measure"] == "relative"

    def decide(self, f: dict) -> Decision:
        """f: lesion_features() of a lesion."""
        x = np.array([[f[k] for k in self.meta["stage1"]["features"]]], float)
        risk, finals = tabular.score(self.members, self.stage2, x, np.array([f["p_last"]]), np.array([f["p_max"]]))
        risk, disagreement, reasons = float(risk[0]), float(tabular.relative_disagreement(finals)[0]), []
        if disagreement > self.meta["disagreement"]["limit"]:
            reasons.append("model_disagreement")
        q = self.meta["conformal"]["quantiles"]
        if sum(1 - p <= q[name] for name, p in (("benign", 1 - risk), ("melanoma", risk))) != 1:
            reasons.append("ambiguous_prediction")
        t = self.meta["thresholds"]
        category = "routine_monitoring" if risk < t["t1"] else "shortened_interval" if risk < t["t2"] else "specialist_referral"
        return Decision(risk, disagreement, category, reasons)
