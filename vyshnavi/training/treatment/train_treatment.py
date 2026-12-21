"""Trains and evaluates the treatment-response model (Week 14 M7 design) and writes treatment.json for the ml-service.

Input: a visit table with one row per visit (columns of simulate_cohort.py: patient, therapy, response,
true_change_w24, weeks, max_diameter, redness, dark_frac, blue_gray_frac; 'course' optional). Today that table is the
SYNTHETIC cohort; with real treated lesions the same script runs on their measurements.

Design:
  * One model for every visit: each patient gives one sample per assessment week W (3, 6, 9, 12, 16, 20) from the
    visits up to W, so the estimate can be re-made at every visit (Week 14's next step for acquired resistance).
  * Features: vyshnavi/melanotrack_addons/treatment.py (the same code the ml-service runs). L2 logistic regression, C = 0.5, for
    P(response); ridge regression for the week-24 % change.
  * Evaluation: 5-fold cross-validation by patient, stratified by response, repeated 5 times; all scores out of fold.
    AUROC per assessment week with a patient bootstrap interval, against a size-only rule and a therapy-only model.
  * Thresholds for 'favourable' / 'persistent': smallest / largest out-of-fold probability with precision >= 0.90.
  * Hard cases: what each course (pseudo-progressor, acquired resistance) is called at each week.

Usage:  python vyshnavi/training/treatment/train_treatment.py [--cohort CSV] [--out DIR]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "ml_service"))
sys.path.insert(0, str(REPO / "vyshnavi"))
sys.path.insert(0, str(HERE))
from melanotrack_addons.treatment import (FEATURES, TreatmentModel, fit_logistic, fit_ridge,  # noqa: E402
                                        treatment_features)

ASSESS = (3, 6, 9, 12, 16, 20)
C, ALPHA, FOLDS, REPEATS, SEED, PRECISION = 0.5, 1.0, 5, 5, 0, 0.90


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def boot_ci(y, s, groups, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(auroc(y[take], s[take]))
    return [float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))]


def samples(visits: pd.DataFrame) -> pd.DataFrame:
    out = []
    for pid, g in visits.groupby("patient", sort=False):
        g = g.sort_values("weeks")
        recs = g[["weeks", "max_diameter", "redness", "dark_frac", "blue_gray_frac"]].to_dict("records")
        for w in ASSESS:
            f = treatment_features([r for r in recs if r["weeks"] <= w], g.therapy.iloc[0])
            if f is None or f["weeks"] < 3:
                continue
            out.append(dict(patient=pid, assess=w, response=int(g.response.iloc[0]),
                            change24=float(g.true_change_w24.iloc[0]), course=g.get("course", pd.Series(["?"])).iloc[0],
                            therapy=g.therapy.iloc[0], **f))
    return pd.DataFrame(out)


def fit(train: pd.DataFrame) -> dict:
    x = train[list(FEATURES)].to_numpy(float)
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    coef, b = fit_logistic(z, train.response.to_numpy(float), c=C)
    rcoef, rb = fit_ridge(z, train.change24.to_numpy(float), alpha=ALPHA)
    return dict(features=list(FEATURES), mean=mean.tolist(), std=std.tolist(),
                logistic={"coef": coef.tolist(), "intercept": b, "C": C}, ridge={"coef": rcoef.tolist(), "intercept": rb, "alpha": ALPHA})


def predict(meta: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    z = (df[meta["features"]].to_numpy(float) - meta["mean"]) / np.array(meta["std"])
    p = 1 / (1 + np.exp(-(z @ np.array(meta["logistic"]["coef"]) + meta["logistic"]["intercept"])))
    return p, z @ np.array(meta["ridge"]["coef"]) + meta["ridge"]["intercept"]


def folds(patients: pd.DataFrame, rng) -> np.ndarray:
    """Stratified fold number per patient."""
    f = np.zeros(len(patients), int)
    for y in (0, 1):
        idx = rng.permutation(np.flatnonzero(patients.response.to_numpy() == y))
        f[idx] = np.arange(len(idx)) % FOLDS
    return f


def thresholds(y, p):
    order = np.sort(np.unique(p))
    fav = next((t for t in order if (p >= t).sum() >= 5 and y[p >= t].mean() >= PRECISION), 1.0)
    per = next((t for t in order[::-1] if (p <= t).sum() >= 5 and (1 - y[p <= t]).mean() >= PRECISION), 0.0)
    return float(fav), float(min(per, fav))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", type=Path, help="visit table; default: a fresh synthetic cohort")
    ap.add_argument("--out", type=Path, default=REPO / "training" / "data" / "treatment")
    a = ap.parse_args()
    if a.cohort:
        visits, source = pd.read_csv(a.cohort), str(a.cohort)
    else:
        from simulate_cohort import simulate
        visits, source = simulate(seed=SEED), "synthetic (simulate_cohort.py, seed 0)"
    s = samples(visits)
    pts = s.drop_duplicates("patient")[["patient", "response"]].reset_index(drop=True)

    oof_p = np.zeros((REPEATS, len(s)))
    oof_c = np.zeros((REPEATS, len(s)))
    oof_base = np.zeros((REPEATS, len(s)))
    rng = np.random.default_rng(SEED)
    for r in range(REPEATS):
        fold_of = dict(zip(pts.patient, folds(pts, rng)))
        f = s.patient.map(fold_of).to_numpy()
        for k in range(FOLDS):
            tr, te = s[f != k], s[f == k]
            meta = fit(tr)
            oof_p[r, f == k], oof_c[r, f == k] = predict(meta, te)
            # therapy-only model: what is known before any follow-up image
            cols = [c for c in FEATURES if c.startswith("therapy_")]
            coef, b = fit_logistic(tr[cols].to_numpy(float), tr.response.to_numpy(float), c=C)
            oof_base[r, f == k] = 1 / (1 + np.exp(-(te[cols].to_numpy(float) @ coef + b)))
    p, change = oof_p.mean(0), oof_c.mean(0)
    y = s.response.to_numpy()
    t_fav, t_per = thresholds(y, p)

    per_week = {}
    for w in ASSESS:
        m = (s.assess == w).to_numpy()
        if m.sum() < 10:
            continue
        g = s.patient.to_numpy()[m]
        per_week[w] = dict(
            patients=int(m.sum()),
            auroc_model=auroc(y[m], p[m]), auroc_model_ci=boot_ci(y[m], p[m], g),
            auroc_size_only=auroc(y[m], -s.size_change.to_numpy()[m]),
            auroc_therapy_only=auroc(y[m], oof_base.mean(0)[m]),
            mae_change_w24=float(np.abs(change[m] - s.change24.to_numpy()[m]).mean()))

    # categories, out of fold, with the same rules as the ml-service
    cats = []
    for i, row in enumerate(s.itertuples()):
        meta = {"features": list(FEATURES), "mean": [0.0] * len(FEATURES), "std": [1.0] * len(FEATURES),
                "logistic": {"coef": [0.0] * len(FEATURES), "intercept": float(np.log(p[i] / (1 - p[i])))},
                "thresholds": {"favourable": t_fav, "persistent": t_per}}
        g = visits[(visits.patient == row.patient) & (visits.weeks <= row.assess)].sort_values("weeks")
        est = TreatmentModel(meta).estimate(g[["weeks", "max_diameter", "redness", "dark_frac", "blue_gray_frac"]].to_dict("records"), row.therapy)
        cats.append(est.response)
    s["category"] = cats
    s["p"] = p
    table = (s.groupby(["course", "assess"]).category.value_counts().unstack(fill_value=0)
             .reindex(columns=["favourable", "persistent", "progression", "pending"], fill_value=0))
    decided = s[s.category.isin(["favourable", "persistent", "progression"])]
    agree = ((decided.category == "favourable") == (decided.response == 1)).mean() if len(decided) else float("nan")

    final = fit(s)
    final["thresholds"] = {"favourable": t_fav, "persistent": t_per}
    final.update(source=source, trained=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 note="RESEARCH ONLY. Trained on a synthetic cohort unless 'source' says otherwise; not for clinical use.")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "treatment.json").write_text(json.dumps(final, indent=1))
    res = dict(source=source, patients=int(len(pts)), responders=int(pts.response.sum()), samples=int(len(s)),
               thresholds=final["thresholds"], per_week=per_week, decided_share=float(len(decided) / len(s)),
               decided_accuracy=float(agree), categories=json.loads(table.to_json(orient="index")))
    (a.out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    md = [f"# Treatment response, out-of-fold ({source})", "",
          "SYNTHETIC data: these numbers check the code, not clinical performance." if "synthetic" in source else "", "",
          f"{len(pts)} patients, {int(pts.response.sum())} responders (>= 30 % smaller at week 24). "
          f"5-fold CV by patient x {REPEATS}.", "",
          "| Week | Patients | AUROC model (95 % CI) | Size only | Therapy only | MAE week-24 change |", "|---|---|---|---|---|---|"]
    for w, d in per_week.items():
        md.append(f"| {w} | {d['patients']} | {d['auroc_model']:.3f} ({d['auroc_model_ci'][0]:.3f}-{d['auroc_model_ci'][1]:.3f}) | "
                  f"{d['auroc_size_only']:.3f} | {d['auroc_therapy_only']:.3f} | {d['mae_change_w24']:.3f} |")
    md += ["", f"Thresholds: favourable >= {t_fav:.3f}, persistent <= {t_per:.3f}. "
           f"{len(decided) / len(s):.0%} of assessments get a category; favourable-vs-not agrees with the week-24 outcome in {agree:.1%}.",
           "", "## Category by course and week", "", table.to_markdown() if hasattr(table, "to_markdown") else table.to_string()]
    (a.out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
