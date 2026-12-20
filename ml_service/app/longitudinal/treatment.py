"""Treatment-response estimate from serial images of a treated lesion (Week 14 module M7, research).

The lesion is measured at every visit with the same outline and alignment code as the risk model. Change since the
treatment baseline (size as in RECIST 1.1, redness, dark and blue-grey areas) feeds an L2 logistic regression that
estimates P(response at week 24), response = longest diameter down by 30 % or more. The estimate is re-made at every
visit, not only at week 6, so that acquired resistance (shrinks, then regrows) is seen.

Output, in the contract's terms (fail-safe: anything uncertain stays "pending"):
  pending      no model file (the default), no visit on/before the treatment start, no visit >= 3 weeks after it, no model file, or the estimate is
               between the two thresholds, or growth inside the immunotherapy pseudo-progression window
  progression  longest diameter up >= 20 % from its smallest value since treatment (RECIST 1.1 progression)
  favourable   P(response) >= t_favourable
  persistent   P(response) <= t_persistent

RESEARCH ONLY: the model shipped with the repo is trained on a SYNTHETIC cohort (training/treatment/). It is not
installed in the model folder by default, so the service keeps returning "pending".
"""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

RESPONSE_TYPES = ("cryotherapy", "topical_therapy", "immunotherapy", "targeted_therapy", "radiotherapy")
THERAPIES = ("immunotherapy", "targeted_therapy", "radiotherapy", "topical_therapy", "cryotherapy")
MIN_WEEKS = 3.0
PSEUDO_PROGRESSION_WEEKS = 12.0  # early growth under immunotherapy may be inflammation, not progression
PROGRESSION_FROM_NADIR = 0.20
FEATURES = ("weeks", "size_change", "size_change_prev", "size_slope", "nadir_change", "from_nadir", "redness_change",
            "redness_peak", "dark_change", "blue_grey_change", *(f"therapy_{t}" for t in THERAPIES))


def treatment_features(visits: list[dict], therapy: str) -> dict | None:
    """visits: ascending, each {'weeks': weeks since treatment start (baseline <= 0), 'max_diameter', 'redness',
    'dark_frac', 'blue_gray_frac'}. Baseline = the last visit at or before the start. None if not estimable."""
    pre = [v for v in visits if v["weeks"] <= 0]
    post = [v for v in visits if v["weeks"] > 0]
    if not pre or not post:
        return None
    base, seq = pre[-1], [pre[-1], *post]
    d = np.array([v["max_diameter"] for v in seq], float)
    pct = d / max(d[0], 1e-6) - 1
    w = np.array([v["weeks"] for v in seq], float)
    w[0] = 0.0
    slope = float(np.polyfit(w, np.log(np.maximum(d, 1e-6)), 1)[0]) * 6 if len(seq) >= 2 else 0.0  # per 6 weeks
    nadir = float(pct.min())
    red = np.array([v["redness"] for v in seq], float) - base["redness"]
    out = dict(weeks=float(w[-1]), size_change=float(pct[-1]), size_change_prev=float(pct[-2]), size_slope=slope,
               nadir_change=nadir, from_nadir=float((1 + pct[-1]) / (1 + nadir) - 1), redness_change=float(red[-1]),
               redness_peak=float(red.max()), dark_change=float(seq[-1]["dark_frac"] - base["dark_frac"]),
               blue_grey_change=float(seq[-1]["blue_gray_frac"] - base["blue_gray_frac"]))
    out.update({f"therapy_{t}": float(therapy == t) for t in THERAPIES})
    return out


# ------------------------------------------------------------------ model (numpy only, also used by training)
def fit_logistic(x: np.ndarray, y: np.ndarray, c: float = 0.5, iters: int = 50) -> tuple[np.ndarray, float]:
    """L2 logistic regression by Newton's method, intercept not penalised (as scikit-learn's lbfgs with C)."""
    n, k = x.shape
    xa = np.hstack([x, np.ones((n, 1))])
    beta = np.zeros(k + 1)
    pen = np.r_[np.full(k, 1.0 / c), 0.0]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(xa @ beta, -30, 30)))
        grad = xa.T @ (p - y) + pen * beta
        hess = (xa * (p * (1 - p))[:, None]).T @ xa + np.diag(pen + 1e-9)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[:-1], float(beta[-1])


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, float]:
    xm, ym = x.mean(0), y.mean()
    xc = x - xm
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))
    return w, float(ym - xm @ w)


@dataclass
class TreatmentEstimate:
    response: str  # contract TreatmentResponse
    p_response: float | None = None
    predicted_change_week24: float | None = None
    reason: str = ""


class TreatmentModel:
    def __init__(self, meta: dict | None):
        self.meta = meta

    @classmethod
    def load(cls, path: Path) -> "TreatmentModel":
        path = Path(path)
        return cls(json.loads(path.read_text()) if path.exists() else None)

    def _vector(self, f: dict) -> np.ndarray:
        m = self.meta
        return (np.array([f[k] for k in m["features"]]) - np.array(m["mean"])) / np.array(m["std"])

    def estimate(self, visits: list[dict], therapy: str) -> TreatmentEstimate:
        if self.meta is None:  # nothing is assessed without an installed model, not even the progression rule
            return TreatmentEstimate("pending", reason="model_files_missing")
        if therapy not in RESPONSE_TYPES:
            return TreatmentEstimate("pending", reason="no_response_assessment_for_this_treatment")
        f = treatment_features(visits, therapy)
        if f is None:
            return TreatmentEstimate("pending", reason="needs_visits_before_and_after_start")
        if f["weeks"] < MIN_WEEKS:
            return TreatmentEstimate("pending", reason="too_early")
        if f["from_nadir"] >= PROGRESSION_FROM_NADIR:
            if therapy == "immunotherapy" and f["weeks"] < PSEUDO_PROGRESSION_WEEKS:
                return TreatmentEstimate("pending", reason="possible_pseudo_progression")
            return TreatmentEstimate("progression", reason="grown_20_percent_from_smallest")
        x = self._vector(f)
        lg = self.meta["logistic"]
        p = float(1 / (1 + np.exp(-(x @ np.array(lg["coef"]) + lg["intercept"]))))
        rg = self.meta.get("ridge")
        change = float(x @ np.array(rg["coef"]) + rg["intercept"]) if rg else None
        t = self.meta["thresholds"]
        if p >= t["favourable"]:
            return TreatmentEstimate("favourable", p, change)
        if p <= t["persistent"]:
            return TreatmentEstimate("persistent", p, change)
        return TreatmentEstimate("pending", p, change, reason="uncertain")


def visits_for_treatment(visit_dates: list[date], features: list[dict | None], start: date) -> list[dict]:
    """Per-visit dicts for treatment_features from visit dates and measurement dicts (visits without outline dropped)."""
    return [dict(weeks=(d - start).days / 7, max_diameter=f["max_diameter"], redness=f["da_skin"], dark_frac=f["dark_frac"],
                 blue_gray_frac=f["blue_gray_frac"]) for d, f in zip(visit_dates, features) if f is not None]
