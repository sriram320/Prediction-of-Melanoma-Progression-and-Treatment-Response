"""WP4b, step 1: why the WP4 warnings fail. Pool C (training) lesions only; no calibration or test lesion is read.

    D:\\ml-venv\\Scripts\\python.exe training\\wp4b\\diagnose.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "v3"))
from common import SPLIT_FILE, WORK  # noqa: E402

FEATS = ["asymmetry", "radial_cv", "compactness", "solidity", "n_colours", "colour_heterogeneity", "blue_gray_frac", "dark_frac", "dE_skin", "L_std",
         "glcm_contrast", "lbp_entropy"]
OLD = ["asymmetry", "radial_cv", "n_colours", "blue_gray_frac", "dark_frac"]


def visits(split: str) -> pd.DataFrame:
    """One row per measured visit of the lesions of one split."""
    assert split != "test", "the v3 test lesions are never used here"
    sp = pd.read_csv(SPLIT_FILE)
    rows = []
    for lid, pid, lab in sp[sp.split == split][["lesion_id", "patient_id", "label"]].itertuples(index=False):
        rec = pickle.loads((WORK / "parts" / f"{lid}.pkl").read_bytes())
        seen = [v for v in rec.get("visits") or [] if v.get("found") and v.get("feats")]
        if len(seen) < 2:
            continue
        for k, v in enumerate(seen):
            prev, base = v.get("change_prev") or {}, v.get("change_base") or {}
            rows.append(dict(lesion=lid, patient=str(pid), label=int(lab), k=k, n=len(seen), years=(v["day"] - seen[0]["day"]) / 365.25,
                             size=0.5 * np.log(v["area_frac"]), pattern_prev=prev.get("pattern_change", np.nan), iou_prev=prev.get("outline_iou", np.nan),
                             pattern_base=base.get("pattern_change", np.nan), ncc_base=base.get("align_ncc", np.nan), **{f: v["feats"][f] for f in FEATS}))
    return pd.DataFrame(rows)


def auroc(y, s):
    ok = np.isfinite(s)
    y, s = np.asarray(y)[ok], np.asarray(s)[ok]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def main():
    d = visits("train")
    g = d.groupby("lesion")
    les = g.agg(label=("label", "first"), patient=("patient", "first"), n=("n", "first"), years=("years", "max"))
    first, last = g.first(), g.last()
    y = les.label.to_numpy()
    print(f"pool C: {len(les):,} lesions with 2+ measured visits, {y.sum()} melanomas ({les[les.label == 1].patient.nunique()} patients)")
    print("\nVISITS AND TIME (median, 25-75 %)")
    for c in ("n", "years"):
        print(f"  {c}: " + " | ".join(f"{t} {q[.5]:.2f} ({q[.25]:.2f}-{q[.75]:.2f})" for t, v in (("melanoma", 1), ("benign", 0)) for q in [les[les.label == v][c].quantile([.25, .5, .75])]))
    print("  share with exactly 2 visits: melanoma %.0f %%, benign %.0f %%" % tuple(100 * (les[les.label == v].n == 2).mean() for v in (1, 0)))
    print("  one more visit, AUROC of visit count alone (fewer = melanoma): %.2f; of follow-up time (shorter = melanoma): %.2f" % (auroc(y, -les.n), auroc(y, -les.years)))
    # visit-to-visit noise: in benign lesions, the spread of the difference between consecutive visits
    dt = np.maximum(les.years, 1 / 12)
    print("\nCHANGE FIRST -> LAST (AUROC, 0.5 = no difference; above = larger in melanoma)")
    print(f"  {'measure':22s} raw   /year  size of change, either way   benign spread first-last vs between neighbouring visits | value at first visit, at last visit")
    out = {}
    for f in ["size", *FEATS]:
        ch = (last[f] - first[f]).to_numpy()
        b = d[d.label == 0]
        step = b.groupby("lesion")[f].diff().dropna()
        out[f] = dict(raw=auroc(y, ch), per_year=auroc(y, ch / dt), magnitude=auroc(y, abs(ch)), first=auroc(y, first[f]), last=auroc(y, last[f]),
                      benign_sd_total=float(np.std(ch[y == 0])), benign_sd_step=float(step.std()))
        r = out[f]
        print(f"  {f:22s} {r['raw']:.2f}  {r['per_year']:.2f}   {r['magnitude']:.2f}   {r['benign_sd_total']:.4g} vs {r['benign_sd_step']:.4g} | {r['first']:.2f}, {r['last']:.2f}")
    print("\nALIGNED PHOTOS")
    pat = g.pattern_prev.max()
    for nme, s in (("largest pattern step", pat), ("pattern step first->last", last.pattern_base), ("lowest outline overlap step", -g.iou_prev.min()), ("poor alignment first->last", -last.ncc_base)):
        print(f"  {nme:28s} AUROC {auroc(y, s.reindex(les.index).to_numpy()):.2f}")
    print("\nSAME, WITHIN VISIT-COUNT GROUPS (raw change)")
    for lab, m in (("2 visits", les.n == 2), ("3 visits", les.n == 3), ("4+ visits", les.n >= 4)):
        m = m.to_numpy()
        print(f"  {lab}: {m.sum():,} lesions, {y[m].sum()} melanomas | " + ", ".join(f"{f} {auroc(y[m], (last[f] - first[f]).to_numpy()[m]):.2f}" for f in ["size", *OLD]) + f", pattern {auroc(y[m], pat.reindex(les.index).to_numpy()[m]):.2f}")
    src = pd.read_csv(WORK / "images.csv", usecols=["lesion_id", "attribution"]).drop_duplicates("lesion_id").set_index("lesion_id").attribution.str[:12].reindex(les.index)
    print("\nBY SOURCE (raw change)")
    for s in src.unique():
        m = (src == s).to_numpy()
        print(f"  {s}: {m.sum():,} lesions, {y[m].sum()} melanomas, median visits {les.n[m].median():.0f}, years {les.years[m].median():.2f} | " + (", ".join(
            f"{f} {auroc(y[m], (last[f] - first[f]).to_numpy()[m]):.2f}" for f in ["size", *OLD]) + f", pattern {auroc(y[m], pat.reindex(les.index).to_numpy()[m]):.2f}" if y[m].sum() >= 5 else "too few melanomas"))

    print("\nTHE FOUR THAT DIFFER MOST, WITHIN ONE SOURCE AND AMONG WELL-ALIGNED PHOTOS (AUROC)")
    ok = (last.ncc_base >= 0.5).reindex(les.index).to_numpy()
    groups = {"all": np.ones(len(les), bool), "well aligned": ok, "Memorial Sloan Kettering": (src == "Memorial Slo").to_numpy(), "ViDIR": (src == "ViDIR Group,").to_numpy(),
              "MSK, 2 visits, well aligned": (src == "Memorial Slo").to_numpy() & (les.n == 2).to_numpy() & ok}
    for name, m in groups.items():
        print(f"  {name}: {y[m].sum()} melanomas of {m.sum():,} | pattern {auroc(y[m], last.pattern_base.to_numpy()[m]):.2f}, " + ", ".join(
            f"{f} {auroc(y[m], (last[f] - first[f]).to_numpy()[m]):.2f}" for f in ("L_std", "colour_heterogeneity", "dE_skin", "lbp_entropy")))
    print(f"  photos that line up: melanoma {ok[y == 1].mean():.0%}, benign {ok[y == 0].mean():.0%}")
    print("\nIS THE CHANGE REAL? benign variance of a difference = 2 x noise + drift x years (fit over neighbouring visits)")
    for f in ("size", *FEATS):
        b = d[d.label == 0]
        dx, t = b.groupby("lesion")[f].diff(), b.groupby("lesion").years.diff()
        m = dx.notna()
        A = np.stack([np.full(m.sum(), 2.0), t[m]], 1)
        lim = np.quantile(abs(dx[m]), 0.99)
        noise, drift = np.linalg.lstsq(A, np.minimum(abs(dx[m]), lim) ** 2, rcond=None)[0]
        print(f"  {f:22s} share of a one-year difference that is noise: {2 * noise / max(2 * noise + max(drift, 0), 1e-30):.0%}")


if __name__ == "__main__":
    main()
