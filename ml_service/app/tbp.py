"""The 3D body scan model (work package WP3, objective O2): is a lesion malignant, from its 3D-TBP measurements.

A model of its own. It shares nothing with the photo models v2 and v3: no input, no score, no cut-off. The frozen "Model A" of
training/wp3 was exported by training/wp3/export_website.py; its trees are scored by longitudinal/tabular.py.
"""
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

NAME, VERSION, FILE = "melanotrack-3d-tbp", "v1", "model.json"
SHA256 = "66d5c357fba51716a91ab539ef37b701baa40dfc1bad67d445a81dd3cd8e272d"
SITES = {"anterior torso": "site_anterior_torso", "head/neck": "site_head_neck", "lower extremity": "site_lower_extremity",
         "posterior torso": "site_posterior_torso", "upper extremity": "site_upper_extremity"}
TILES = {"3D: XP": 1.0, "3D: white": 0.0}
MAX_LESIONS = 200
# what belongs together when one thing at a time is set to the middle value of the training lesions
GROUPS = {
    "size": ["tbp_lv_areaMM2", "tbp_lv_minorAxisMM", "tbp_lv_perimeterMM", "clin_size_long_diam_mm"],
    "shape": ["tbp_lv_area_perim_ratio", "tbp_lv_eccentricity", "tbp_lv_norm_border", "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle"],
    "colour": ["tbp_lv_A", "tbp_lv_B", "tbp_lv_C", "tbp_lv_H", "tbp_lv_L"],
    "contrast": ["tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm"],
    "uneven_colour": ["tbp_lv_color_std_mean", "tbp_lv_norm_color", "tbp_lv_radial_color_std_max", "tbp_lv_stdL"],
    "skin": ["tbp_lv_Aext", "tbp_lv_Bext", "tbp_lv_Cext", "tbp_lv_Hext", "tbp_lv_Lext", "tbp_lv_stdLExt"],
    "place": ["tbp_lv_x", "tbp_lv_y", "tbp_lv_z", *SITES.values(), "site_missing"],
    "age": ["age"],
    "sex": ["sex_male"],
    "light": ["tile_xp"],
}


class TbpModel:
    def __init__(self, folder: Path):
        data = (Path(folder) / FILE).read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError(f"{NAME}/{VERSION}/{FILE} is not the frozen model (wrong checksum)")
        m = json.loads(data)
        self.columns, self.cutoff, self.model = m["columns"], m["cutoff"], m["model"]
        self.typical, self.range = np.array([m["typical"][c] for c in self.columns]), [m["training_range"][c] for c in self.columns]
        self.measured = [c for c in self.columns if c.startswith("tbp_lv_")] + ["clin_size_long_diam_mm"]
        assert sorted(sum(GROUPS.values(), [])) == sorted(self.columns)

    @property
    def required(self) -> list[str]:
        """The columns a file needs, named as in the ISIC 2024 (SLICE-3D) metadata."""
        return [*self.measured, "age_approx", "sex", "anatom_site_general", "tbp_tile_type"]

    def parse(self, row: dict) -> tuple[np.ndarray, list[str]]:
        """One row of the file -> the model's 41 inputs, as in training/wp3/wp3.py features(), and what is wrong with the row."""
        text = {k: str(row.get(k) or "").strip() for k in self.required}
        value, errors = {}, []

        def number(column, name, optional=False):
            if text[column] == "" and optional:
                value[name] = np.nan  # the model was trained with missing values here
                return
            try:
                value[name] = float(text[column])
            except ValueError:
                value[name] = np.nan
            if not math.isfinite(value[name]):
                errors.append(f"{column} is missing" if text[column] == "" else f"{column} is not a number")
                value[name] = np.nan

        for c in self.measured:
            number(c, c)
        number("age_approx", "age", optional=True)
        value["sex_male"] = {"male": 1.0, "female": 0.0}.get(text["sex"].lower(), np.nan)
        if text["sex"] and text["sex"].lower() not in ("male", "female"):
            errors.append("sex must be male, female or empty")
        site = text["anatom_site_general"].lower()
        if site and site not in SITES:
            errors.append(f"anatom_site_general must be empty or one of: {', '.join(SITES)}")
        value.update({c: float(site == s) for s, c in SITES.items()}, site_missing=float(site == ""))
        if text["tbp_tile_type"] not in TILES:
            errors.append(f"tbp_tile_type must be one of: {', '.join(TILES)}")
        value["tile_xp"] = TILES.get(text["tbp_tile_type"], np.nan)
        return np.array([value[c] for c in self.columns], float), errors

    def scores(self, X: np.ndarray) -> np.ndarray:
        from .longitudinal.tabular import member_proba
        return member_proba(self.model, X)

    def explain(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """The score of every lesion with one group of inputs set to the middle value of the training lesions: real reruns."""
        out = {}
        for key, names in GROUPS.items():
            Z, cols = X.copy(), [self.columns.index(n) for n in names]
            Z[:, cols] = self.typical[cols]
            out[key] = self.scores(Z)
        return out

    def outside(self, x: np.ndarray) -> list[str]:
        """Measurements beyond everything the model saw in training."""
        return [c for c, v, (lo, hi) in zip(self.columns, x, self.range) if v < lo or v > hi]

    def score_rows(self, rows: list[dict]) -> list[dict]:
        parsed = [self.parse(r) for r in rows]
        good = [i for i, (_, errors) in enumerate(parsed) if not errors]
        out = [dict(errors=errors, score=None, flagged=None, effects=[], outside_training=[], head_neck=False) for _, errors in parsed]
        if good:
            X = np.array([parsed[i][0] for i in good])
            s, effects = self.scores(X), self.explain(X)
            for k, i in enumerate(good):
                out[i].update(score=round(float(s[k]), 6), flagged=bool(s[k] >= self.cutoff), outside_training=self.outside(X[k]),
                              head_neck=bool(X[k][self.columns.index("site_head_neck")]),
                              effects=[dict(key=g, score_without=round(float(v[k]), 6)) for g, v in effects.items()])
        return out


@lru_cache(maxsize=1)
def get_model() -> TbpModel:
    return TbpModel(Path(os.environ.get("MODELS_ROOT") or "/models") / NAME / VERSION)
