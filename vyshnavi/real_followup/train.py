"""Trains a lesion-level risk model on REAL follow-up and tests it once on the 634 held-out ISIC lesions.

Inputs: training/data/real_followup/{train,test}.pkl from extract.py. Patients in the test set never appear in
training. Label: melanoma (histopathology) vs benign follow-up.

Feature groups (all scale-free, because real visits have no common physical scale):
  image   melanoma probability at the last visit, its maximum and first value, logit change per year
  change  after lesion-centred alignment, first -> last visit: pattern change inside the lesion, outline overlap,
          new and lost area; change in asymmetry, border, colour count, dark and blue-grey share, colour spread,
          texture; embedding distance; relative-area change (zoom-confounded, kept so the model can learn to
          ignore it); months of follow-up, number of visits
  last    the same scale-free measurements at the last visit

Models compared on the test set (all chosen and tuned with 5-fold cross-validation by patient on the training set
only): single image (melanoma probability at the last visit), change only, and image + change + last. Gradient
boosting (scikit-learn HistGradientBoosting) and L2 logistic regression are both tried; the one with the higher
cross-validated AUROC is used.

Categories as the website uses them, with thresholds from the training cross-validation:
  specialist referral   score >= the cut-off that catches 90 % of training melanomas
  shortened interval    score >= the cut-off that catches 98 %
  routine monitoring    otherwise
  no category (referred) if fewer than two visits have an outline (those lesions are not scored).

  python vyshnavi/real_followup/train.py
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "temporal"))
from evaluate_real import auprc, auroc, boot  # noqa: E402

WORK = REPO / "training" / "data" / "real_followup"
OUT = REPO / "vyshnavi" / "results" / "real_model_isic_2026-12-21"
SCALE_FREE = ["asymmetry", "compactness", "radial_cv", "solidity", "colour_heterogeneity", "n_colours", "dark_frac",
              "blue_gray_frac", "dE_skin", "L_std", "glcm_contrast", "lbp_entropy"]
CHANGE = ["pattern_change", "outline_iou", "new_area_frac", "lost_area_frac", "align_ncc", "align_ok"]
SEED, SENS_REFER, SENS_SHORT = 0, 0.90, 0.98


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def lesion_features(rec) -> dict | None:
    vs = [v for v in rec["visits"] if v.get("found")]
    if len(vs) < 2:
        return None
    first, last = vs[0], vs[-1]
    years = max((last["day"] - first["day"]) / 365.25, 1 / 12)
    p = np.array([v["p_mel"] for v in vs])
    e0, e1 = first["emb"] / np.linalg.norm(first["emb"]), last["emb"] / np.linalg.norm(last["emb"])
    f = dict(p_last=p[-1], p_max=p.max(), p_first=p[0], logit_change_per_year=(logit(p[-1]) - logit(p[0])) / years,
             emb_distance=float(1 - e0 @ e1), months=years * 12, n_visits=len(vs),
             log_area_frac_change=float(np.log(last["area_frac"] / first["area_frac"])),
             sharpness_last=last["sharpness"], glare_last=last["glare"], ood_last=last["ood"])
    ch = last.get("change_base") or {}
    for k in CHANGE:
        f[f"chg_{k}"] = ch.get(k, np.nan)
    prev = [v["change_prev"]["pattern_change"] for v in vs[1:] if v.get("change_prev")]
    f["chg_pattern_max_step"] = max(prev) if prev else np.nan
    for k in SCALE_FREE:
        a, b = first["feats"][k], last["feats"][k]
        f[f"d_{k}"], f[f"last_{k}"] = b - a, b
    return f


def table(recs) -> pd.DataFrame:
    rows = []
    for r in recs:
        f = lesion_features(r)
        rows.append(dict(lesion_id=r["lesion_id"], participant_id=r["participant_id"], label=r["label"],
                         scored=f is not None, **(f or {})))
    return pd.DataFrame(rows)


GROUPS = {
    "single image": ["p_last"],
    "change only": ["logit_change_per_year", "emb_distance", "months", "n_visits", "log_area_frac_change",
                    "chg_pattern_max_step", *[f"chg_{k}" for k in CHANGE], *[f"d_{k}" for k in SCALE_FREE]],
}
GROUPS["image + change"] = ["p_last", "p_max", "p_first", *GROUPS["change only"], *[f"last_{k}" for k in SCALE_FREE]]


def models():
    return {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000, class_weight="balanced")),
        "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                                           class_weight="balanced", random_state=SEED),
    }


def folds(groups, y, k=5, seed=SEED):
    """Patient-grouped folds, melanoma patients spread evenly."""
    rng = np.random.default_rng(seed)
    pats = pd.DataFrame(dict(g=groups, y=y)).groupby("g").y.max()
    f = {}
    for val in (1, 0):
        ids = rng.permutation(pats[pats == val].index.to_numpy())
        f.update({g: i % k for i, g in enumerate(ids)})
    return np.array([f[g] for g in groups])


def prep(df, cols):
    return df[cols].to_numpy(float)


def cv_scores(df, cols, make):
    x, y = prep(df, cols), df.label.to_numpy(int)
    fold = folds(df.participant_id.to_numpy(), y)
    out = np.zeros(len(df))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = make()
        xt = np.nan_to_num(x[tr]) if not isinstance(m, HistGradientBoostingClassifier) else x[tr]
        m.fit(xt, y[tr])
        xe = np.nan_to_num(x[te]) if not isinstance(m, HistGradientBoostingClassifier) else x[te]
        out[te] = m.predict_proba(xe)[:, 1]
    return out


def fit(df, cols, make):
    m = make()
    x = prep(df, cols)
    m.fit(x if isinstance(m, HistGradientBoostingClassifier) else np.nan_to_num(x), df.label.to_numpy(int))
    return lambda d: m.predict_proba(prep(d, cols) if isinstance(m, HistGradientBoostingClassifier)
                                     else np.nan_to_num(prep(d, cols)))[:, 1]


def cut_for_sensitivity(y, s, sens):
    pos = np.sort(s[y == 1])
    return float(pos[int(np.floor((1 - sens) * len(pos)))]) if len(pos) else 1.0


def main():
    train = table(pickle.loads((WORK / "train.pkl").read_bytes()))
    test = table(pickle.loads((WORK / "test.pkl").read_bytes()))
    tr = train[train.scored & train.label.isin([0, 1])].reset_index(drop=True)
    te_all = test[test.label.isin([0, 1])].reset_index(drop=True)
    te = te_all[te_all.scored].reset_index(drop=True)
    tr["label"], te["label"] = tr.label.astype(int), te.label.astype(int)
    print(f"train {len(tr)} lesions ({tr.label.sum()} melanomas, {tr.participant_id.nunique()} patients); "
          f"test {len(te)} scored of {len(te_all)} ({te.label.sum()} melanomas)")

    res = dict(train_lesions=int(len(tr)), train_melanomas=int(tr.label.sum()), train_patients=int(tr.participant_id.nunique()),
               test_lesions=int(len(te)), test_melanomas=int(te.label.sum()), test_unscored=int(len(te_all) - len(te)),
               cv={}, test={})
    y, g = te.label.to_numpy(), te.participant_id.to_numpy()
    best = {}
    for name, cols in GROUPS.items():
        for mname, make in models().items():
            if name == "single image" and mname == "boosting":
                continue
            s = cv_scores(tr, cols, make)
            a = auroc(tr.label.to_numpy(), s)
            res["cv"][f"{name} / {mname}"] = a
            if name not in best or a > best[name][0]:
                best[name] = (a, mname, s)
    for name, (a_cv, mname, s_cv) in best.items():
        score = fit(tr, GROUPS[name], models()[mname])(te)
        res["test"][name] = dict(model=mname, cv_auroc=a_cv, auroc=auroc(y, score), auroc_ci=boot(y, score, g, auroc),
                                 auprc=auprc(y, score))
        te[f"score_{name}"] = score
        best[name] = (a_cv, mname, s_cv, score)

    # paired comparison with the single image
    rng = np.random.default_rng(SEED)
    ug = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in ug}
    s1, s2 = te["score_single image"].to_numpy(), te["score_image + change"].to_numpy()
    diffs = []
    for _ in range(2000):
        t = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        diffs.append(auroc(y[t], s2[t]) - auroc(y[t], s1[t]))
    res["test"]["image + change minus single image"] = [float(np.nanmean(diffs)), *map(float, np.nanquantile(diffs, [0.025, 0.975]))]

    # production v2 on the same lesions (first real run)
    prod = pd.read_csv(REPO / "vyshnavi" / "results" / "real_followup_isic_2026-12-20" / "lesions.csv")
    prod = prod[prod.n_visits == prod.groupby("lesion_id").n_visits.transform("max")].set_index("lesion_id")
    pv = te.lesion_id.map(prod.risk)
    m = pv.notna().to_numpy()
    res["test"]["production v2 (same lesions with a risk)"] = dict(lesions=int(m.sum()), auroc=auroc(y[m], pv[m].to_numpy()),
                                                                   new_model_same_lesions=auroc(y[m], s2[m]))

    # categories
    a_cv, mname, s_cv, s_te = best["image + change"]
    ytr = tr.label.to_numpy()
    t_refer, t_short = cut_for_sensitivity(ytr, s_cv, SENS_REFER), cut_for_sensitivity(ytr, s_cv, SENS_SHORT)
    t_short = min(t_short, t_refer)
    cat = np.where(s_te >= t_refer, "specialist_referral", np.where(s_te >= t_short, "shortened_interval", "routine_monitoring"))
    te["category"] = cat
    table_cat = pd.crosstab(te.label.map({1: "melanoma", 0: "benign"}), te.category)
    res["categories"] = json.loads(table_cat.to_json(orient="index"))
    res["thresholds"] = dict(specialist_referral=t_refer, shortened_interval=t_short,
                             rule=f"cut-offs catching {SENS_REFER:.0%} / {SENS_SHORT:.0%} of training melanomas in CV")
    res["unscored_test_lesions_are_referred"] = int(len(te_all) - len(te))
    ben = te[te.label == 0]
    res["benign_not_routine"] = float((ben.category != "routine_monitoring").mean())
    res["melanoma_routine"] = int(((te.label == 1) & (te.category == "routine_monitoring")).sum())
    res["align_ok_share_test"] = float(te.chg_align_ok.mean())

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    te[["lesion_id", "participant_id", "label", "category", "score_single image", "score_change only",
        "score_image + change", "chg_align_ok", "chg_align_ncc"]].to_csv(OUT / "test_scores.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
