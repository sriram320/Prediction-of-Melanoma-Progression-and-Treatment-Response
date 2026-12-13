"""Explanations for the clinician (Week 6, M10): difference map, Grad-CAM overlay with a deletion test, change summary."""
import cv2
import numpy as np

from .features import FEATURE_GROUPS  # noqa: F401  (documents where the measurement names come from)
from .texture import rgb2lab

DELTA_E_SHOWN = 10  # smaller colour differences are not highlighted (Week 6, Table 5)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference (Sharma, Wu & Dalal, 2005)."""
    l1, a1, b1 = np.moveaxis(np.asarray(lab1, np.float64), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(lab2, np.float64), -1, 0)
    c_mean7 = ((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(c_mean7 / (c_mean7 + 25.0 ** 7)))
    ap1, ap2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, ap1)) % 360, np.degrees(np.arctan2(b2, ap2)) % 360
    grey = c1 * c2 == 0
    dh = h2 - h1
    dh = np.where(grey, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    d_l, d_c, d_h = l2 - l1, c2 - c1, 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh) / 2)
    lm, cm = (l1 + l2) / 2, (c1 + c2) / 2
    hs = h1 + h2
    hm = np.where(grey, hs, np.where(np.abs(h1 - h2) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    s_l = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    s_c, s_h = 1 + 0.045 * cm, 1 + 0.015 * cm * t
    r_t = (-2 * np.sqrt(cm ** 7 / (cm ** 7 + 25.0 ** 7))
           * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2)))))
    x, y, z = d_l / s_l, d_c / s_c, d_h / s_h
    return np.sqrt(np.maximum(x ** 2 + y ** 2 + z ** 2 + r_t * y * z, 0))


_STOPS = [(0.0, (10, 14, 40)), (0.33, (23, 195, 217)), (0.66, (250, 200, 50)), (1.0, (240, 90, 70))]


def overlay(rgb: np.ndarray, heat: np.ndarray, size: int = 600) -> np.ndarray:
    """Colour-mapped heat (0-1) over a grey copy of the picture."""
    heat = np.clip(heat, 0, 1)
    stops = np.array([s for s, _ in _STOPS])
    colours = np.array([c for _, c in _STOPS], np.float32)
    cmap = np.stack([np.interp(heat, stops, colours[:, k]) for k in range(3)], -1)
    grey = np.repeat(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    alpha = (0.7 * np.clip(heat * 1.4, 0, 1))[..., None]
    out = np.clip(grey * (1 - alpha) + cmap * alpha, 0, 255).astype(np.uint8)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_LINEAR)


def difference_map(base, latest, matrix) -> np.ndarray:
    """Colour change between the first and the latest visit inside both outlines, after alignment.

    The skin around the lesion is brought to the same average colour first, so different lighting is not shown as
    a change of the lesion.
    """
    side = base.frame.shape[0]
    warped = cv2.warpAffine(latest.frame, matrix, (side, side), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    inside = cv2.warpAffine(np.full((side, side), 255, np.uint8), matrix, (side, side)) > 250
    w_mask = cv2.warpAffine(latest.mask, matrix, (side, side), flags=cv2.INTER_NEAREST) > 0
    union = (base.mask > 0) | w_mask
    region = cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    valid = inside & (base.frame.max(2) > 35) & (warped.max(2) > 35)
    skin = valid & ~(cv2.dilate(union.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    lab0 = rgb2lab(cv2.GaussianBlur(base.frame, (0, 0), 1.2) / 255.0)
    lab1 = rgb2lab(cv2.GaussianBlur(warped, (0, 0), 1.2) / 255.0)
    if skin.sum() > 200:
        lab1 = lab1 - lab1[skin].mean(0) + lab0[skin].mean(0)
    delta = ciede2000(lab0, lab1) * (region & valid)
    heat = np.where(delta > DELTA_E_SHOWN, np.clip(delta / 40, 0, 1), 0)
    return overlay(base.frame, cv2.GaussianBlur(heat.astype(np.float32), (0, 0), 1.5))


def saliency_map(vision, analysis, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Grad-CAM for the melanoma output on one visit, and whether it passes the deletion test: painting over the most
    highlighted fifth of the picture must lower the melanoma score more than painting over the least highlighted one."""
    side = analysis.frame.shape[0]
    cam = cv2.resize(vision.gradcam(analysis).astype(np.float32), (side, side), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, 1)
    square = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    fill = np.median(square.reshape(-1, 3), axis=0).astype(np.uint8)

    def margin(img):
        z = vision.encode(img, views=1)[0][0]
        rest = np.delete(z, vision.mel)
        return float(z[vision.mel] - np.log(np.exp(rest - rest.max()).sum()) - rest.max())

    order = np.argsort(cam, axis=None, kind="stable")
    n = order.size // 5
    scores = []
    for part in (order[-n:], order[:n]):
        img = square.copy()
        img.reshape(-1, 3)[part] = fill
        scores.append(margin(img))
    passed = bool(cam.max() > 0 and scores[0] < scores[1])
    # the classifier saw the whole picture squashed to a square: undo that before drawing over the undistorted frame
    h, w = analysis.size
    to_frame = analysis.to_frame @ np.diag([w / side, h / side, 1.0])
    return overlay(analysis.frame, cv2.warpAffine(cam, to_frame, (side, side), flags=cv2.INTER_LINEAR)), passed


def change_summary(first, last, span: str) -> list[str]:
    """Template sentences only (Week 4 M10). `first` and `last` map measurement names to values."""
    def pct(a, b):
        return b / a - 1 if abs(a) > 1e-6 else 0.0

    growth, diameter = pct(first["area"], last["area"]), pct(first["max_diameter"], last["max_diameter"])
    out = [f"Lesion area {'increased' if growth > 0 else 'decreased'} by {abs(growth) * 100:.0f}% between {span}."
           if abs(growth) >= 0.10 else f"Lesion area is stable (within 10%) between {span}."]
    if abs(diameter) >= 0.10:
        out.append(f"The largest diameter {'increased' if diameter > 0 else 'decreased'} by {abs(diameter) * 100:.0f}%.")
    colour = pct(first["colour_heterogeneity"], last["colour_heterogeneity"])
    out.append(f"Colour variation within the lesion {'increased' if colour > 0 else 'decreased'} by {abs(colour) * 100:.0f}%."
               if abs(colour) >= 0.15 else "Colour variation is stable.")
    darker = first["dL_skin"] - last["dL_skin"]
    if abs(darker) >= 5:
        out.append(f"The lesion has become {'darker' if darker > 0 else 'lighter'} compared with the skin around it.")
    if last["blue_gray_frac"] - first["blue_gray_frac"] >= 0.05:
        out.append("The blue-grey area has increased.")
    asym = last["asymmetry"] - first["asymmetry"]
    out.append(f"Shape asymmetry {'increased' if asym > 0 else 'decreased'} ({first['asymmetry']:.2f} to {last['asymmetry']:.2f})."
               if abs(asym) >= 0.05 else "Shape asymmetry is stable.")
    if pct(first["compactness"], last["compactness"]) > 0.2:
        out.append("The border has become more irregular.")
    return out
