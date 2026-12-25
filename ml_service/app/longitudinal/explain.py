"""Explanations for the clinician (Week 6, M10): difference map, Grad-CAM overlay with a deletion test, change summary."""
import cv2
import numpy as np

from .features import FEATURE_GROUPS  # noqa: F401  (documents where the measurement names come from)
from .texture import rgb2lab

DELTA_E_SHOWN = 10  # smaller colour differences are not marked (Week 6, Table 5)
PANEL = 480         # pixels per photo in the difference map
OUTSIDE = (238, 239, 234)  # outside the photo
MIN_SKIN = 0.02     # of the panel: less skin than this around the lesion cannot even out the lighting
MIN_SPOT = 0.002    # of the compared area: smaller specks are not marked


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


def difference_map(first: np.ndarray, first_mask: np.ndarray, last: np.ndarray, last_mask: np.ndarray,
                   to_first: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Two real photos of a lesion side by side, the later one turned and scaled onto the first, with a line around the
    areas inside the outlines whose colour differs clearly. Returns (picture, share of the compared area that is marked);
    no picture if too little skin is visible around the lesion to even out the lighting. Only call it for photos that
    could be aligned.

    The masks are 0/1 in the pixels of their photo; `to_first` (3x3) maps pixels of `last` to pixels of `first`.
    The skin around the lesion is brought to the same typical colour first, so different lighting is not shown as a
    change of the lesion. Hair, glare and pressure can still be marked: this shows image change, nothing more.
    """
    def place(picture, m, nearest=False):
        shrink = np.sqrt(abs(np.linalg.det(m[:2, :2])))
        if shrink < 0.67 and not nearest:  # shrink large photos properly, without jagged edges
            h, w = picture.shape[:2]
            small = cv2.resize(picture, (max(1, round(w * shrink)), max(1, round(h * shrink))), interpolation=cv2.INTER_AREA)
            m, picture = m @ np.diag([w / small.shape[1], h / small.shape[0], 1.0]), small
        return cv2.warpAffine(picture, m[:2], (PANEL, PANEL), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                              borderValue=OUTSIDE)

    # a square around both outlines, in pixels of the first photo
    def edge(mask, m):
        lines, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        xy = np.concatenate(lines)[:, 0].T
        return (m @ np.vstack([xy, np.ones(xy.shape[1])]))[:2]
    box = np.hstack([edge(first_mask, np.eye(3)), edge(last_mask, to_first)])
    centre, side = (box.min(1) + box.max(1)) / 2, max(16.0, 1.5 * (box.max(1) - box.min(1)).max())
    k = PANEL / side
    crop = np.array([[k, 0, PANEL / 2 - k * centre[0]], [0, k, PANEL / 2 - k * centre[1]], [0, 0, 1]])

    pictures, outlines, seen = [], [], np.ones((PANEL, PANEL), bool)
    for rgb, mask, m in ((first, first_mask, crop), (last, last_mask, crop @ to_first)):
        p = place(rgb, m)
        inside = place(np.full(rgb.shape[:2], 255, np.uint8), m, nearest=True) == 255
        # the black ring of the dermoscope: dark areas that reach the edge (a dark lesion does not; thin hairs are ignored)
        dark = cv2.morphologyEx(((p.max(2) <= 35) | ~inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        _, labels = cv2.connectedComponents(np.pad(dark, 1, constant_values=1))
        ring = cv2.dilate(((labels == labels[0, 0]) & (labels > 0)).astype(np.uint8), np.ones((9, 9), np.uint8))[1:-1, 1:-1] > 0
        seen &= inside & ~ring
        pictures.append(p)
        outlines.append(place((mask > 0).astype(np.uint8), m, nearest=True) == 1)
    union = (outlines[0] | outlines[1]).astype(np.uint8)
    region = (cv2.dilate(union, np.ones((15, 15), np.uint8)) > 0) & seen
    skin = seen & ~(cv2.dilate(union, np.ones((41, 41), np.uint8)) > 0)
    if skin.sum() < MIN_SKIN * PANEL ** 2 or not region.any():
        return None, 0.0
    # light multiplies the colours, so the later photo is scaled per colour channel (in linear light) until its skin matches
    light = [(cv2.GaussianBlur(p, (0, 0), 3) / 255.0) ** 2.2 for p in pictures]
    gain = np.median(light[0][skin], 0) / np.maximum(np.median(light[1][skin], 0), 1e-4)
    delta = ciede2000(rgb2lab(light[0] ** (1 / 2.2)), rgb2lab(np.clip(light[1] * gain, 0, 1) ** (1 / 2.2)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((delta > DELTA_E_SHOWN) & region).astype(np.uint8))
    big = [c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] >= MIN_SPOT * region.sum()]
    marked = np.isin(labels, big)

    lines, _ = cv2.findContours(marked.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for p in pictures:
        cv2.drawContours(p, lines, -1, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.drawContours(p, lines, -1, (255, 214, 0), 2, cv2.LINE_AA)
    gap = np.full((PANEL, 16, 3), 255, np.uint8)
    return np.hstack([pictures[0], gap, pictures[1]]), float(marked.sum() / region.sum())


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
