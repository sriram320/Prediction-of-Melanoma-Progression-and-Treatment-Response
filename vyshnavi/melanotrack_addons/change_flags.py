"""Named high-risk change flags between two visits of one lesion (temporal risk, research).

Each flag compares the latest visit with the baseline using the 29 measurements of features.py, already in baseline
pixels (tokens.measure). They follow the criteria used in digital dermoscopy follow-up: enlargement, asymmetric
growth, a more irregular border, a new colour, blue-grey or dark areas appearing.

Thresholds are NOT set by hand: `fit_thresholds` puts each one at a fixed quantile (default 95 %) of the same change
in benign lesions that did not progress, so each flag fires in about 5 % of benign follow-ups. Train them with
vyshnavi/training/temporal/fit_change_flags.py on real serial data when it is available; the values fitted on simulated
follow-up only describe the simulator.

The flags explain a result; they never lower a risk category and never replace the safety checks.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DAYS_PER_MONTH = 30.44

# flag -> (how the change is measured, sentence shown when it fires)
FLAGS = {
    "enlargement": ("log ratio of the mean diameter per year", "The lesion has grown faster than most benign lesions."),
    "asymmetric_growth": ("increase in asymmetry", "The lesion has become more asymmetric."),
    "border_irregularity": ("increase in radial variation of the border", "The border has become more irregular."),
    "new_colour": ("increase in the number of dermoscopic colours", "A new colour has appeared."),
    "blue_grey_area": ("increase in the blue-grey share of the lesion", "Blue-grey areas have appeared or grown."),
    "darkening": ("increase in the dark brown or black share of the lesion", "Dark areas have appeared or grown."),
}
MIN_MONTHS = 1.0  # growth per year is not computed over shorter spans (noise from camera and outline)


def change_vector(base: dict, latest: dict, months: float) -> dict:
    """Change from the baseline to the latest visit, one value per flag. Larger = more suspicious."""
    span_years = max(months, MIN_MONTHS) / 12
    return {
        "enlargement": float(np.log(max(latest["eq_diameter"], 1e-6) / max(base["eq_diameter"], 1e-6)) / span_years),
        "asymmetric_growth": float(latest["asymmetry"] - base["asymmetry"]),
        "border_irregularity": float(latest["radial_cv"] - base["radial_cv"]),
        "new_colour": float(latest["n_colours"] - base["n_colours"]),
        "blue_grey_area": float(latest["blue_gray_frac"] - base["blue_gray_frac"]),
        "darkening": float(latest["dark_frac"] - base["dark_frac"]),
    }


@dataclass
class FlagResult:
    flags: list[str]
    sentences: list[str]
    values: dict


class ChangeFlags:
    """Thresholds from change_flags.json (written by fit_thresholds). Without the file nothing is flagged."""

    def __init__(self, thresholds: dict | None = None):
        self.thresholds = thresholds or {}

    @classmethod
    def load(cls, path: Path) -> "ChangeFlags":
        path = Path(path)
        if not path.exists():
            return cls()
        meta = json.loads(path.read_text())
        return cls({k: float(v) for k, v in meta["thresholds"].items() if k in FLAGS})

    def evaluate(self, features: list[dict | None], days: list[int]) -> FlagResult:
        """features: per-visit measurement dicts (None where no outline), days since baseline per visit."""
        seen = [(f, d) for f, d in zip(features, days) if f is not None]
        if len(seen) < 2 or not self.thresholds:
            return FlagResult([], [], {})
        (base, d0), (latest, d1) = seen[0], seen[-1]
        values = change_vector(base, latest, (d1 - d0) / DAYS_PER_MONTH)
        fired = [k for k in FLAGS if k in self.thresholds and values[k] > self.thresholds[k]]
        return FlagResult(fired, [FLAGS[k][1] for k in fired], values)


def fit_thresholds(benign_changes: list[dict], quantile: float = 0.95, min_step: dict | None = None) -> dict:
    """Threshold per flag = `quantile` of its change in benign follow-ups, never below `min_step` (e.g. one new colour
    needs at least +1, so 0.5 for a count that is usually 0)."""
    min_step = {"new_colour": 0.5, **(min_step or {})}
    out = {}
    for k in FLAGS:
        v = np.array([c[k] for c in benign_changes if np.isfinite(c[k])])
        if len(v) < 20:
            continue  # too few benign follow-ups to place a threshold
        out[k] = max(float(np.quantile(v, quantile)), min_step.get(k, -np.inf))
    return out
