"""Metrics of the single v3 test run (training/v3/PROTOCOL.md, section g, and the amendment of 23 Dec 2026).

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/evaluate_test.py

Reads the saved scores only (training/data/v3/test_scores_v3.csv, test_scores_v2.csv when present); nothing is
re-scored and nothing frozen is changed. Writes results/v3_2026-12-23/: results.json, results.md and test_scores.csv
(one row per test lesion: label, v3 risk, comparators, checks, outcome; no images).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HER_TEST, REPO, SPLIT_FILE, WORK  # noqa: E402

sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "temporal"))
from evaluate_real import auprc, auroc  # noqa: E402  (Vyshnavi's functions; ties count one half)

OUT = REPO / "results" / "v3_2026-12-23"
HER_MODEL = REPO / "vyshnavi" / "results" / "real_model_isic_2026-12-21" / "test_scores.csv"
B, SEED = 2000, 0
OUTCOMES = ["specialist", "shortened", "routine", "no category"]
IMAGE_REASONS = ["analysis_failed", "low_image_quality", "out_of_distribution", "no_lesion_found", "outline_low_confidence",
                 "registration_uncertain", "not_scored"]
V2_CAT = {"specialist_referral": "specialist", "shortened_interval": "shortened", "routine_monitoring": "routine"}


def resamples(groups: np.ndarray):
    rng = np.random.default_rng(SEED)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    return [np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(B)]


def ci(v):
    return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]


def rank_metrics(y, s, rs):
    return dict(lesions=int(len(y)), melanomas=int(y.sum()), prevalence=float(y.mean()),
                auroc=auroc(y, s), auroc_ci=ci([auroc(y[t], s[t]) for t in rs]),
                auprc=auprc(y, s), auprc_ci=ci([auprc(y[t], s[t]) for t in rs]))


def paired(y, a, b, rs):
    d = [auroc(y[t], a[t]) - auroc(y[t], b[t]) for t in rs]
    return dict(difference=auroc(y, a) - auroc(y, b), ci=ci(d), includes_zero=bool(ci(d)[0] <= 0 <= ci(d)[1]))


def outcome_table(d: pd.DataFrame, col: str) -> dict:
    return {lab: {o: int(((d[col] == o) & (d.label == v)).sum()) for o in OUTCOMES} for lab, v in (("melanoma", 1), ("benign", 0))}


def sens_spec(d: pd.DataFrame, t: float) -> dict:
    m, b = d[d.label == 1], d[d.label == 0]
    return dict(cutoff=t, sensitivity=float((m.risk >= t).mean()) if len(m) else None, melanomas_at_or_above=int((m.risk >= t).sum()),
                melanomas=int(len(m)), specificity=float((b.risk < t).mean()) if len(b) else None,
                benign_below=int((b.risk < t).sum()), benign=int(len(b)))


def source(attr: str) -> str:
    a = str(attr).lower()
    return ("UQ" if "queensland" in a else "ViDIR" if "vienna" in a or "vidir" in a else "MSK" if "sloan" in a
            else "MEL-SELF" if "mel-self" in a or "melself" in a or "sydney" in a else "other")


def main():
    fz = json.loads((HERE / "frozen.json").read_text(encoding="utf-8"))
    info = json.loads((WORK / "test_scores_v3.json").read_text())
    d = pd.read_csv(WORK / "test_scores_v3.csv")
    d["reasons"] = d.reasons.fillna("")
    sp = pd.read_csv(SPLIT_FILE).set_index("lesion_id")
    d["her_test"] = d.lesion_id.map(sp.her_test).astype(bool)
    img = pd.read_csv(WORK / "images.csv")
    d["source"] = d.lesion_id.map(img.groupby("lesion_id").attribution.first().map(source))
    th, t1, t2 = fz["thresholds"], fz["thresholds"]["t1"], fz["thresholds"]["t2"]
    res = dict(model="v3 (frozen " + fz["frozen_at"] + ", protocol commit " + fz["protocol_commit"][:7] + ")",
               scored_at=info["scored_at"], parity_test_rows=info["parity_test_rows"], change_only_comparator=info["change_only"],
               bootstrap=f"{B} patient resamples, seed {SEED}, 2.5 and 97.5 percentiles")

    # ------------------------------------------------ counts
    res["test_set"] = dict(lesions=int(len(d)), melanomas=int(d.label.sum()), patients=int(d.patient_id.nunique()),
                           scored=int(d.scored.sum()), scored_melanomas=int(d[d.scored].label.sum()),
                           not_scored_referred=int((~d.scored).sum()),
                           vyshnavi_lesions=int(d.her_test.sum()), new_lesions=int((~d.her_test).sum()),
                           new_lesions_melanomas=int(d[~d.her_test].label.sum()))

    # ------------------------------------------------ ranking, every scored lesion (checks off)
    s = d[d.scored].reset_index(drop=True)
    y, g = s.label.to_numpy(int), s.patient_id.astype(str).to_numpy()
    rs = resamples(g)
    scores = {"v3 (stage 2)": "risk", "stage 1 alone (no classifier input)": "stage1", "single image (p_last)": "p_last",
              "change only": "change_only"}
    res["ranking"] = {k: rank_metrics(y, s[c].to_numpy(float), rs) for k, c in scores.items()}
    main_cmp = paired(y, s.risk.to_numpy(float), s.p_last.to_numpy(float), rs)
    res["v3_minus_single_image"] = main_cmp | dict(
        statement="Follow-up was not shown to add anything over the latest image." if main_cmp["includes_zero"]
        else "The interval for v3 minus the latest image excludes zero.")
    res["v3_minus_change_only"] = paired(y, s.risk.to_numpy(float), s.change_only.to_numpy(float), rs)
    res["v3_minus_stage1"] = paired(y, s.risk.to_numpy(float), s.stage1.to_numpy(float), rs)

    # ------------------------------------------------ categories with every check on
    res["outcomes_all_checks"] = dict(all_lesions=outcome_table(d, "outcome"),
                                      share_given_category=float((d.outcome != "no category").mean()),
                                      melanomas_given_category=int(((d.outcome != "no category") & (d.label == 1)).sum()))
    reasons = sorted({r for x in d.reasons for r in x.split(";") if r})
    res["reasons"] = {r: dict(lesions=int(d.reasons.str.contains(r).sum()), melanomas=int((d.reasons.str.contains(r) & (d.label == 1)).sum()),
                              only_reason=int((d.reasons == r).sum())) for r in reasons}
    given = d[d.outcome != "no category"]
    res["at_cutoffs_lesions_given_a_category"] = dict(t1=sens_spec(given, t1), t2=sens_spec(given, t2))

    # disagreement: both measures, on lesions reaching the check (scored, no image/outline/alignment reason)
    reach = d.scored & ~d.reasons.apply(lambda x: any(r in x.split(";") for r in IMAGE_REASONS))
    used = d.reasons.str.contains("model_disagreement")
    res["disagreement"] = dict(
        measure_used=fz["disagreement"]["measure"], reaching_check=int(reach.sum()), melanomas_reaching=int((reach & (d.label == 1)).sum()),
        used_measure=dict(stopped=int((reach & used).sum()), melanomas=int((reach & used & (d.label == 1)).sum())),
        original_measure_would_stop=dict(stopped=int((reach & d.would_stop_absolute).sum()),
                                         melanomas=int((reach & d.would_stop_absolute & (d.label == 1)).sum())),
        stopped_alone=int((d.reasons == "model_disagreement").sum()))

    # ------------------------------------------------ checks off
    s_nc = s.assign(category=s.category_no_checks)
    res["outcomes_checks_off"] = dict(scored_lesions=outcome_table(s_nc, "category"),
                                      t1=sens_spec(s, t1), t2=sens_spec(s, t2))

    # ------------------------------------------------ conformal coverage (lesions reaching the conformal step)
    cs = d[reach & ~used].copy()
    cs["true"] = np.where(cs.label == 1, "melanoma", "benign")
    cs["covered"] = [t in str(c).split("+") for t, c in zip(cs.true, cs.conformal_set)]
    cs["vb"] = cs.visits.clip(upper=5).map(lambda v: "5+" if v >= 5 else str(v))
    res["conformal_coverage"] = dict(
        target=1 - fz["conformal"]["alpha"], lesions=int(len(cs)), marginal=float(cs.covered.mean()),
        per_outcome={k: dict(n=int(len(x)), coverage=float(x.covered.mean())) for k, x in cs.groupby("true")},
        by_visits={k: dict(n=int(len(x)), coverage=float(x.covered.mean())) for k, x in cs.groupby("vb")},
        single_outcome_share=float((cs.conformal_set.str.count(r"\+") == 0).mean()))

    # ------------------------------------------------ subgroups
    sub = {}
    for name, m in (("Vyshnavi's 463 (scored before)", d.her_test), ("new 1,420 (all benign)", ~d.her_test)):
        x = d[m]
        xb = x[(x.label == 0) & (x.outcome != "no category")]
        e = dict(lesions=int(len(x)), melanomas=int(x.label.sum()), outcomes=outcome_table(x, "outcome"),
                 share_given_category=float((x.outcome != "no category").mean()),
                 specificity_t1_given_category=float((xb.risk < t1).mean()) if len(xb) else None,
                 specificity_t1_checks_off=float((x[x.scored & (x.label == 0)].risk < t1).mean()))
        if x.label.sum() and (x.scored & (x.label == 0)).any():
            xs = x[x.scored]
            e["ranking_v3"] = rank_metrics(xs.label.to_numpy(int), xs.risk.to_numpy(float), resamples(xs.patient_id.astype(str).to_numpy()))
        sub[name] = e
    res["subgroups"] = sub
    res["by_source"] = {k: dict(lesions=int(len(x)), melanomas=int(x.label.sum()), **{o: int((x.outcome == o).sum()) for o in OUTCOMES})
                        for k, x in d.groupby("source")}

    # ------------------------------------------------ Vyshnavi's model on her lesions in test
    hm = pd.read_csv(HER_MODEL)
    h = s.merge(hm[["lesion_id", "score_image + change"]], on="lesion_id")
    if len(h):
        yh, rh = h.label.to_numpy(int), resamples(h.patient_id.astype(str).to_numpy())
        res["vyshnavi_model_same_lesions"] = dict(
            lesions=int(len(h)), melanomas=int(yh.sum()), vyshnavi=rank_metrics(yh, h["score_image + change"].to_numpy(float), rh),
            v3=rank_metrics(yh, h.risk.to_numpy(float), rh), v3_minus_vyshnavi=paired(yh, h.risk.to_numpy(float), h["score_image + change"].to_numpy(float), rh))

    # ------------------------------------------------ v2 on the same lesions
    v2p = WORK / "test_scores_v2.csv"
    if v2p.exists():
        v2 = pd.read_csv(v2p)
        v2 = v2[v2.n_visits == v2.groupby("lesion_id").n_visits.transform("max")].drop_duplicates("lesion_id").set_index("lesion_id")
        d["v2_risk"] = d.lesion_id.map(v2.risk)
        d["v2_outcome"] = d.lesion_id.map(v2.category.map(V2_CAT)).fillna("no category")
        d["v2_reasons"] = d.lesion_id.map(v2.reasons).fillna("")
        both = d[d.scored & d.v2_risk.notna()]
        yb, rb = both.label.to_numpy(int), resamples(both.patient_id.astype(str).to_numpy())
        res["v2"] = dict(lesions_run=int(d.lesion_id.isin(v2.index).sum()), errors=int(v2.get("error", pd.Series(dtype=str)).notna().sum()),
                         outcomes_all_checks=outcome_table(d, "v2_outcome"), share_given_category=float((d.v2_outcome != "no category").mean()),
                         same_lesions=dict(v2=rank_metrics(yb, both.v2_risk.to_numpy(float), rb), v3=rank_metrics(yb, both.risk.to_numpy(float), rb),
                                           v3_minus_v2=paired(yb, both.risk.to_numpy(float), both.v2_risk.to_numpy(float), rb)))
        # reproduction of her stored v2 results on her lesions (full sequence)
        hv = pd.read_csv(HER_TEST)
        hv = hv[hv.n_visits == hv.groupby("lesion_id").n_visits.transform("max")].drop_duplicates("lesion_id").set_index("lesion_id")
        ids = [i for i in d[d.her_test].lesion_id if i in hv.index and i in v2.index]
        same_risk = [abs(round(v2.risk[i], 4) - hv.risk[i]) < 1e-9 if pd.notna(hv.risk[i]) and pd.notna(v2.risk[i]) else pd.isna(hv.risk[i]) == pd.isna(v2.risk[i]) for i in ids]
        same_cat = [str(v2.category[i]) == str(hv.category[i]) for i in ids]
        same_rsn = [str(v2.reasons[i]) == str(hv.reasons[i]) for i in ids]
        res["v2_reproduction_vyshnavi"] = dict(lesions=len(ids), same_risk=int(sum(same_risk)), same_category=int(sum(same_cat)),
                                               same_reasons=int(sum(same_rsn)),
                                               differing=[i for i, a, b, c in zip(ids, same_risk, same_cat, same_rsn) if not (a and b and c)][:50])

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["lesion_id", "patient_id", "label", "visits", "scored", "her_test", "source", "risk", "stage1", "p_last", "change_only",
            "mi", "relative_disagreement", "would_stop_absolute", "conformal_set", "category_no_checks", "reasons", "outcome"]
    cols += [c for c in ("v2_risk", "v2_outcome", "v2_reasons") if c in d]
    d[cols].to_csv(OUT / "test_scores.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
