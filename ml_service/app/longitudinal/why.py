"""Why a model gave its score: the same model run again with one thing changed at a time.

  visit    the visit is left out, and everything that depends on it is worked out again
  change   one measured property is set back to its value at the first visit, as if it had not changed
  typical  (v3) an input that is not a change is set to its median over the 3,101 scored calibration lesions of v3

Nothing here feeds back into the score, the category or the checks. The effects do not add up to the score, because the
models combine their inputs. They describe the model, not the lesion.
"""
import numpy as np

from .followup import SCALE_FREE
from .tokens import FEATURES

# model v2: which of its 29 measurements belong to one property
V2_GROUPS = {
    "size": ["area", "eq_diameter", "max_diameter", "perimeter"],
    "asymmetry": ["asymmetry", "asym_major", "asym_minor"],
    "border": ["compactness", "fractal_dim", "radial_cv", "border_sharpness", "solidity", "convexity", "eccentricity"],
    "colour": ["dL_skin", "da_skin", "db_skin", "dE_skin", "colour_heterogeneity", "n_colours", "L_mean", "L_std"],
    "dark": ["dark_frac"],
    "blue_grey": ["blue_gray_frac"],
    "texture": ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "lbp_entropy"],
}
# model v3: the same for its 12 measurements; its other inputs are handled one by one below
V3_GROUPS = {
    "asymmetry": ["asymmetry"],
    "border": ["compactness", "radial_cv", "solidity"],
    "colour": ["colour_heterogeneity", "n_colours", "dE_skin", "L_std"],
    "dark": ["dark_frac"],
    "blue_grey": ["blue_gray_frac"],
    "texture": ["glcm_contrast", "lbp_entropy"],
}
assert sorted(sum(V2_GROUPS.values(), [])) == sorted(FEATURES) and sorted(sum(V3_GROUPS.values(), [])) == sorted(SCALE_FREE)
# medians over v3's scored calibration lesions (training/v3/split.csv), 24 Dec 2026
V3_TYPICAL = {"p_last": 0.0007369901286438107, "p_max": 0.0022842190228402615, "n_visits": 3, "months": 12.090349075975357,
              "chg_align_ncc": 0.9199462831020355}


def v2_unchanged(emb: np.ndarray, p_logit: np.ndarray, feats: np.ndarray):
    """(property, inputs of the sequence model as if that property had stayed as in the first visit)"""
    for key, names in V2_GROUPS.items():
        f, cols = np.array(feats), [FEATURES.index(n) for n in names]
        f[:, cols] = f[0, cols]
        yield key, (emb, p_logit, f)
    yield "image", (np.repeat(emb[:1], len(emb), 0), np.repeat(p_logit[:1], len(p_logit)), feats)


def v3_unchanged(f: dict):
    """(property, lesion_features() as if that property had stayed as in the first visit)"""
    yield "size", {**f, "log_area_frac_change": 0.0}
    for key, names in V3_GROUPS.items():
        yield key, {**f, **{f"d_{n}": 0.0 for n in names}, **{f"last_{n}": f[f"last_{n}"] - f[f"d_{n}"] for n in names}}
    yield "pattern", {**f, "chg_pattern_change": 0.0, "chg_pattern_max_step": 0.0}
    yield "outline", {**f, "chg_outline_iou": 1.0, "chg_new_area_frac": 0.0, "chg_lost_area_frac": 0.0}
    yield "image", {**f, "p_last": f["p_first"], "p_max": f["p_first"]}


def v3_typical(f: dict):
    for key, names in {"image_level": ["p_last", "p_max"], "schedule": ["n_visits", "months"], "alignment": ["chg_align_ncc"]}.items():
        yield key, {**f, **{n: V3_TYPICAL[n] for n in names}}
