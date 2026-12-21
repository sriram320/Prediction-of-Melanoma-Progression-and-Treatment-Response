"""A SYNTHETIC treatment cohort for developing the treatment-response module (Week 14 M7 design). No patient data.

160 patients, one measurable cutaneous melanoma lesion each, on immunotherapy or targeted therapy. Visits at weeks
0 (baseline, treatment starts that day), 3, 6, 9, 12, 16, 20 and 24; 10 % of follow-up visits are missed.
Per visit the generator writes the measurements the image pipeline produces (features.py): longest diameter in
pixels, redness (a* mean), dark and blue-grey shares of the lesion, each with measurement noise.

Courses (hidden 'course' column, kept only for the hard-case analysis):
  responder             shrinks (faster on targeted therapy); immunotherapy responders redden early
  stable                changes less than +-15 % by week 24
  progressor            grows steadily
  pseudo_progressor     immunotherapy only: grows and reddens in the first weeks, then shrinks
  acquired_resistance   shrinks, then regrows from week 10-18
Label (as in Week 14, RECIST 1.1-inspired): response = longest diameter down >= 30 % at week 24 (true size).

These numbers only test that the code works. They say nothing about patients.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

WEEKS = np.array([0, 3, 6, 9, 12, 16, 20, 24], float)
COURSES = {"responder": 62, "stable": 35, "progressor": 42, "pseudo_progressor": 10, "acquired_resistance": 11}


def true_change(course: str, therapy: str, t: np.ndarray, rng) -> np.ndarray:
    """Fractional change of the true longest diameter at weeks t."""
    if course == "responder":
        depth, tau = rng.uniform(-0.9, -0.3), rng.uniform(3, 7) if therapy == "targeted_therapy" else rng.uniform(7, 14)
        return depth * (1 - np.exp(-t / tau))
    if course == "stable":
        return rng.uniform(-0.15, 0.15) * t / 24
    if course == "progressor":
        return rng.uniform(0.25, 1.0) * t / 24
    if course == "pseudo_progressor":
        bump, peak = rng.uniform(0.2, 0.5), rng.uniform(3, 6)
        return bump * (t / peak) * np.exp(1 - t / peak) + rng.uniform(-0.85, -0.35) * (1 - np.exp(-t / 12))
    if course == "acquired_resistance":
        depth, tau, tr, r = rng.uniform(-0.7, -0.3), rng.uniform(3, 7), rng.uniform(10, 18), rng.uniform(0.03, 0.09)
        shrink = depth * (1 - np.exp(-np.minimum(t, tr) / tau))
        return (1 + shrink) * np.exp(r * np.maximum(t - tr, 0)) - 1
    raise ValueError(course)


def simulate(n_scale: float = 1.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, pid = [], 0
    for course, n in COURSES.items():
        for _ in range(int(round(n * n_scale))):
            therapy = "immunotherapy" if course == "pseudo_progressor" else (
                "targeted_therapy" if course == "acquired_resistance" and rng.random() < 0.8 else
                ("immunotherapy" if rng.random() < 0.6 else "targeted_therapy"))
            change = true_change(course, therapy, WEEKS, rng)
            y = int(change[-1] <= -0.30)
            d0 = rng.uniform(60, 200)
            red0, dark0, blue0 = rng.uniform(8, 20), rng.uniform(0.1, 0.5), rng.uniform(0.0, 0.1)
            shrink = np.clip(-change, 0, None)  # regression shows as lighter, blue-grey areas
            inflam = (therapy == "immunotherapy") * (course in ("responder", "pseudo_progressor")) * rng.uniform(3, 8)
            peak = rng.uniform(3, 6)
            for k, (w, c) in enumerate(zip(WEEKS, change)):
                if k > 0 and rng.random() < 0.10:
                    continue  # missed visit
                rows.append(dict(
                    patient=f"S{pid:03d}", course=course, therapy=therapy, response=y, true_change_w24=float(change[-1]),
                    weeks=float(w), true_change=float(c),
                    max_diameter=float(d0 * (1 + c) * np.exp(rng.normal(0, 0.06))),
                    redness=float(red0 + inflam * (w / peak) * np.exp(1 - w / peak) + rng.normal(0, 1.5)),
                    dark_frac=float(np.clip(dark0 * (1 - 0.6 * shrink[k]) + 0.15 * max(c, 0) + rng.normal(0, 0.04), 0, 1)),
                    blue_gray_frac=float(np.clip(blue0 + 0.15 * shrink[k] + rng.normal(0, 0.02), 0, 1))))
            pid += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "training" / "data" / "treatment" / "cohort.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df = simulate(seed=a.seed)
    df.to_csv(a.out, index=False)
    print(f"{df.patient.nunique()} patients, {len(df)} visits, {df.drop_duplicates('patient').response.mean():.2f} responders -> {a.out}")
