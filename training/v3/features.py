"""Lesion features and safety checks for model v3 (training/v3/PROTOCOL.md, sections c and f).

Features come from Vyshnavi's `lesion_features` (vyshnavi/real_followup/train.py), imported unchanged. The safety
checks use the 8-view values measure.py stores for calibration and test visits, with v2's limits read from the
installed v2 model files. A check is applied to every visit of the lesion.
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

from common import REPO, SPLIT_FILE, WORK

sys.path.insert(0, str(REPO / "vyshnavi"))
from real_followup.train import CHANGE, SCALE_FREE, folds, lesion_features  # noqa: E402,F401

PARTS = WORK / "parts"
V2 = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v2"

FEAT34 = ["months", "n_visits", "log_area_frac_change", "chg_pattern_max_step", *[f"chg_{k}" for k in CHANGE],
          *[f"d_{k}" for k in SCALE_FREE], *[f"last_{k}" for k in SCALE_FREE]]
CLASSIFIER5 = ["p_last", "p_max", "p_first", "logit_change_per_year", "emb_distance"]
REASONS = ["analysis_failed", "low_image_quality", "out_of_distribution", "no_lesion_found", "outline_low_confidence",
           "registration_uncertain"]
assert len(FEAT34) == 34


def limits() -> dict:
    checks = json.loads((V2 / "sequence.json").read_text(encoding="utf-8"))["image_checks"]
    ood = json.loads((V2 / "classifier.json").read_text(encoding="utf-8"))["ood"]["tau_ood"]
    return dict(sharpness_min=float(checks["sharpness_min"]), glare_max=float(checks["glare_max"]), tau_ood=float(ood),
                mask_area_min=30, mask_confidence_min=0.85, align_ncc_min=0.5)


def image_reasons(rec: dict, f: dict | None, lim: dict) -> list[str]:
    """Checks of section (f) before the model, on every visit; the alignment check uses first -> last."""
    vs = rec.get("visits") or []
    out = set()
    if rec.get("error") or not vs:
        out.add("analysis_failed")
    for v in vs:
        if "error" in v or "safety_error" in v or v.get("sharpness8") is None:
            out.add("analysis_failed")
            continue
        if v["sharpness8"] < lim["sharpness_min"] or v["glare8"] > lim["glare_max"]:
            out.add("low_image_quality")
        if v["ood8"] > lim["tau_ood"]:
            out.add("out_of_distribution")
        if not v.get("found") or v["mask_area8"] < lim["mask_area_min"]:
            out.add("no_lesion_found")
        elif v.get("mask_conf8") is None or v["mask_conf8"] < lim["mask_confidence_min"]:
            out.add("outline_low_confidence")
    if f is None or not (f.get("chg_align_ok") == 1):
        out.add("registration_uncertain")
    return [r for r in REASONS if r in out]


def table(splits: set[str], safety: bool) -> pd.DataFrame:
    """One row per lesion of the given splits: features (NaN when not scored), `scored`, and the check reasons."""
    sp = pd.read_csv(SPLIT_FILE)
    sp = sp[sp.split.isin(splits)]
    lim = limits()
    rows = []
    for lid, pid, lab, split in zip(sp.lesion_id, sp.patient_id, sp.label, sp.split):
        rec = pickle.loads((PARTS / f"{lid}.pkl").read_bytes())
        f = lesion_features(rec) if not rec.get("error") else None
        row = dict(lesion_id=lid, patient_id=str(pid), label=int(lab), split=split, visits=len(rec.get("visits") or []),
                   scored=f is not None)
        row.update({k: (f or {}).get(k, np.nan) for k in CLASSIFIER5 + FEAT34})
        if safety:
            row["reasons"] = ";".join(image_reasons(rec, f, lim))
        rows.append(row)
    return pd.DataFrame(rows)
