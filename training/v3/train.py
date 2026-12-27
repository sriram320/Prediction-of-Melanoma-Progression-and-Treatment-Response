"""Trains and freezes model v3 under rule R2 (training/v3/PROTOCOL.md, sections b2, d, e and f). No test lesion is read.

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/train.py            (full run, writes training/v3/frozen.json)
  D:\\ml-venv\\Scripts\\python.exe -u training/v3/train.py --quick    (one setting per family, 1 repeat, scratch output)

1. Stage 1, pool C (training split): every grid setting of the three families on the 34 classifier-free features,
   3 x 5 patient-grouped folds (seeds 0-2, melanoma patients spread evenly). Criterion: AUROC of the pooled
   out-of-fold scores of each repeat, averaged over the 3 repeats. Best setting per family; a family within 0.005
   of the best is preferred in the order logistic, boosting, forest.
2. The chosen setting is refitted as 5 members on 5 patient-bootstrap resamples of pool C (seeds 0-4) and exported
   to JSON. From here on every score comes from the numpy evaluator the ml-service uses; it must match
   scikit-learn to 1e-9 on every training and calibration row, or the run stops.
3. Stage 2 on the calibration split: L2 logistic regression, C = 1.0, on standardised logit(p_last), logit(p_max)
   and logit(mean stage-1 probability); 5 patient folds (seed 0) give out-of-fold scores; scaling is fitted inside
   each fold. The final stage 2 is refitted on all scored calibration lesions.
4. On out-of-fold calibration scores: the disagreement limit, 95th percentile on lesions passing the image, outline and
   alignment checks, for both measures (mutual information between the 5 final member scores, and that divided by the
   entropy of their mean). Amendment of 23 Dec 2026: the relative measure is used if it stops at most half of the
   calibration melanomas reaching the check; otherwise the absolute one, with the conformal quantiles (alpha 0.10)
   and the cut-offs fitted before the disagreement check (option 1). With the relative measure they are fitted on
   lesions that also pass it.

Progress lines (model, setting, fold, cross-validation score) are printed at least every 10 s and written to
training/data/logs/train_<time>.log.
"""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, WORK, Log, eta  # noqa: E402
from export import export, export_stage2  # noqa: E402
from features import FEAT34, REASONS, folds, limits, table  # noqa: E402

sys.path.insert(0, str(REPO / "ml_service"))
from app.longitudinal import tabular  # noqa: E402

assert sklearn.__version__ == "1.5.2", f"scikit-learn {sklearn.__version__}; the protocol pins 1.5.2"

K, REPEATS, MEMBERS, ALPHA, SENS, BENIGN_Q, C2, TIE = 5, (0, 1, 2), 5, 0.10, 0.95, 0.95, 1.0, 0.005
ORDER = ("logistic", "boosting", "forest")
GRID = {
    "logistic": [dict(C=c) for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)],
    "boosting": [dict(max_depth=d, learning_rate=lr, max_iter=it, l2_regularization=l2)
                 for d in (2, 3, 4) for lr in (0.03, 0.1) for it in (100, 300) for l2 in (0, 1)],
    "forest": [dict(max_depth=d, min_samples_leaf=m, max_features=f)
               for d in (4, 6, None) for m in (5, 20) for f in ("sqrt", 0.3)],
}


def make(family: str, s: dict, seed: int = 0):
    if family == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=s["C"], max_iter=10000, class_weight="balanced"))
    if family == "boosting":
        return HistGradientBoostingClassifier(**s, min_samples_leaf=20, class_weight="balanced", early_stopping=False,
                                              random_state=seed)
    return RandomForestClassifier(n_estimators=300, **s, class_weight="balanced", n_jobs=8, random_state=seed)


def label(s: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in s.items())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bootstrap_rows(groups: np.ndarray, seed: int) -> np.ndarray:
    pats = np.unique(groups)
    draw = np.random.default_rng(seed).choice(pats, len(pats), replace=True)
    idx = {p: np.flatnonzero(groups == p) for p in pats}
    return np.concatenate([idx[p] for p in draw])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    grid = {f: g[:1] for f, g in GRID.items()} if a.quick else GRID
    repeats = REPEATS[:1] if a.quick else REPEATS
    out = Path(a.out) if a.out else (WORK / "model")
    frozen_path = (out / "frozen.json") if a.quick else (HERE / "frozen.json")
    cv_path = (out / "cv_stage1.csv") if a.quick else (HERE / "cv_stage1.csv")
    out.mkdir(parents=True, exist_ok=True)
    log = Log("train_quick" if a.quick else "train")
    t_start = time.time()

    state = dict(line="starting")
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(10):
            log(state["line"])

    threading.Thread(target=heartbeat, daemon=True).start()

    # ------------------------------------------------------------------ data
    log.header("STEP 1 of 4: FEATURES (training and calibration lesions only; no test lesion is read)")
    lim = limits()
    tr_all = table({"train"}, safety=False)
    cal_all = table({"calibration"}, safety=True)
    tr = tr_all[tr_all.scored].reset_index(drop=True)
    cal = cal_all[cal_all.scored].reset_index(drop=True)
    log(f"training (pool C): {len(tr_all):,} lesions, {len(tr):,} scored (2+ visits with a lesion found), "
        f"{int(tr.label.sum())} melanomas, {tr.patient_id.nunique()} patients")
    log(f"calibration: {len(cal_all):,} lesions, {len(cal):,} scored, {int(cal.label.sum())} melanomas, "
        f"{cal.patient_id.nunique()} patients")
    X, y, g = tr[FEAT34].to_numpy(float), tr.label.to_numpy(int), tr.patient_id.to_numpy()

    # ------------------------------------------------------------------ stage 1 cross-validation
    log.header("STEP 2 of 4: STAGE 1 CROSS-VALIDATION in pool C (34 classifier-free features)")
    n_fits = sum(len(v) for v in grid.values()) * len(repeats) * K
    fold_of = {r: folds(g, y, K, seed=r) for r in repeats}
    rows, done, t0 = [], 0, time.time()
    for family in ORDER:
        for s in grid[family]:
            aucs, fold_aucs = [], []
            for r in repeats:
                oof = np.zeros(len(y))
                for k in range(K):
                    state["line"] = (f"training: model {family} | setting {label(s)} | repeat {r + 1}/{len(repeats)} "
                                     f"fold {k + 1}/{K} | fits {done:,}/{n_fits:,} | time left {eta(done, n_fits, t0)}")
                    trn, val = fold_of[r] != k, fold_of[r] == k
                    m = make(family, s, seed=0).fit(X[trn], y[trn])
                    oof[val] = m.predict_proba(X[val])[:, 1]
                    fold_aucs.append(roc_auc_score(y[val], oof[val]) if 0 < y[val].sum() < val.sum() else np.nan)
                    done += 1
                aucs.append(roc_auc_score(y, oof))
            mean = float(np.mean(aucs))
            rows.append(dict(family=family, setting=json.dumps(s), cv_auroc=mean, repeat_aurocs=json.dumps([round(v, 5) for v in aucs]),
                             fold_auroc_sd=float(np.nanstd(fold_aucs))))
            log(f"training: model {family} | setting {label(s)} | all {len(repeats) * K} folds | cross-validation AUROC {mean:.4f} "
                f"(repeats {', '.join(f'{v:.4f}' for v in aucs)})")
    cv = pd.DataFrame(rows)
    cv.to_csv(cv_path, index=False)
    best = cv.loc[cv.groupby("family").cv_auroc.idxmax()].set_index("family")
    top = best.cv_auroc.max()
    family = next(f for f in ORDER if best.loc[f, "cv_auroc"] >= top - TIE)
    setting = json.loads(best.loc[family, "setting"])
    log(f"best per family: " + "; ".join(f"{f} {best.loc[f, 'cv_auroc']:.4f} ({label(json.loads(best.loc[f, 'setting']))})" for f in ORDER))
    log(f"CHOSEN: {family} ({label(setting)}), cross-validation AUROC {best.loc[family, 'cv_auroc']:.4f}; "
        f"best overall {top:.4f}; tie-break within {TIE}")

    # ------------------------------------------------------------------ members + export + parity
    log.header("STEP 3 of 4: 5 PATIENT-BOOTSTRAP MEMBERS, JSON EXPORT AND PARITY WITH SCIKIT-LEARN")
    Xc = cal[FEAT34].to_numpy(float)
    X_all = tr_all[FEAT34].to_numpy(float)
    members, member_info, worst = [], [], 0.0
    for i in range(MEMBERS):
        state["line"] = f"training: member {i + 1}/{MEMBERS} | model {family} | setting {label(setting)}"
        idx = bootstrap_rows(g, seed=i)
        m = make(family, setting, seed=i).fit(X[idx], y[idx])
        d = export(m)
        p = out / f"stage1_member_{i}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        members.append(d)
        diff = max(float(np.max(np.abs(tabular.member_proba(d, Z) - m.predict_proba(Z)[:, 1]))) for Z in (X_all, Xc))
        worst = max(worst, diff)
        member_info.append(dict(file=p.name, sha256=sha(p), bootstrap_seed=i, rows=int(len(idx)),
                                patients=int(len(np.unique(g[idx]))), melanomas=int(y[idx].sum()), parity_max_abs_diff=diff))
        log(f"training: member {i + 1}/{MEMBERS} fitted on {len(idx):,} rows ({len(np.unique(g[idx]))} distinct patients, "
            f"{int(y[idx].sum())} melanoma rows) | numpy vs scikit-learn max difference {diff:.2e}")
    if worst > 1e-9:
        log(f"STOPPED: the numpy evaluator differs from scikit-learn by {worst:.2e} (> 1e-9). Nothing is frozen.")
        sys.exit(1)

    # ------------------------------------------------------------------ stage 2 + calibration rules
    log.header("STEP 4 of 4: STAGE 2 ON CALIBRATION PATIENTS, THEN DISAGREEMENT LIMIT, CONFORMAL SETS, CUT-OFFS")
    yc, gc = cal.label.to_numpy(int), cal.patient_id.to_numpy()
    P1 = tabular.stage1(members, Xc)                       # (5, n) from the numpy evaluator
    pl, pm = cal.p_last.to_numpy(float), cal.p_max.to_numpy(float)
    clip = tabular.LOGIT_CLIP
    Z = np.stack([tabular.logit(pl), tabular.logit(pm), tabular.logit(P1.mean(0))], 1)
    fold = folds(gc, yc, K, seed=0)
    risk, finals = np.zeros(len(yc)), np.zeros((MEMBERS, len(yc)))
    for k in range(K):
        state["line"] = f"training: stage 2 | logistic C={C2} | calibration fold {k + 1}/{K}"
        trn, val = fold != k, fold == k
        sc = StandardScaler().fit(Z[trn])
        lr = LogisticRegression(C=C2, max_iter=10000).fit(sc.transform(Z[trn]), yc[trn])
        s2 = export_stage2(sc, lr, clip)
        risk[val] = tabular.stage2(s2, pl[val], pm[val], P1.mean(0)[val])
        for i in range(MEMBERS):
            finals[i, val] = tabular.stage2(s2, pl[val], pm[val], P1[i, val])
        log(f"training: stage 2 | calibration fold {k + 1}/{K} | {int(val.sum())} lesions, {int(yc[val].sum())} melanomas "
            f"| out-of-fold AUROC {roc_auc_score(yc[val], risk[val]) if 0 < yc[val].sum() < val.sum() else float('nan'):.4f}")
    mi = tabular.mutual_information(finals)
    log(f"stage 2 out-of-fold AUROC on all {len(yc):,} scored calibration lesions: {roc_auc_score(yc, risk):.4f} "
        f"(stage-1 mean alone {roc_auc_score(yc, P1.mean(0)):.4f}, p_last alone {roc_auc_score(yc, pl):.4f}; in-sample "
        f"calibration figures, not results)")
    sc = StandardScaler().fit(Z)
    lr = LogisticRegression(C=C2, max_iter=10000).fit(sc.transform(Z), yc)
    s2 = export_stage2(sc, lr, clip)
    s2_path = out / "stage2.json"
    s2_path.write_text(json.dumps(s2), encoding="utf-8")
    s2_diff = float(np.max(np.abs(tabular.stage2(s2, pl, pm, P1.mean(0)) - lr.predict_proba(sc.transform(Z))[:, 1])))
    if s2_diff > 1e-9:
        log(f"STOPPED: stage 2 numpy vs scikit-learn differs by {s2_diff:.2e}. Nothing is frozen.")
        sys.exit(1)

    reasons = cal.reasons.fillna("")
    img_ok = (reasons == "").to_numpy()
    rel = tabular.relative_disagreement(finals)
    mel_ok = img_ok & (yc == 1)
    measures = {}
    for name, v in (("absolute", mi), ("relative", rel)):
        lim_v = float(np.quantile(v[img_ok], 0.95))
        stop_v = img_ok & (v > lim_v)
        measures[name] = dict(limit=lim_v, reaching_check=int(img_ok.sum()), melanomas_reaching=int(mel_ok.sum()),
                              stopped=int(stop_v.sum()), stopped_melanomas=int((stop_v & (yc == 1)).sum()),
                              stopped_benign=int((stop_v & (yc == 0)).sum()))
        log(f"disagreement, {name} measure: limit {lim_v:.6f} (95th percentile on {int(img_ok.sum()):,} lesions passing the image, "
            f"outline and alignment checks) stops {int(stop_v.sum())} of them: {measures[name]['stopped_melanomas']} of "
            f"{int(mel_ok.sum())} melanomas, {measures[name]['stopped_benign']} benign")
    # amendment of 23 Dec 2026 (PROTOCOL.md, f): relative measure if it stops at most half of these melanomas,
    # otherwise the absolute measure (as in v2) with the conformal sets and cut-offs fitted before the disagreement check
    use_rel = measures["relative"]["stopped_melanomas"] <= mel_ok.sum() // 2
    measure = "relative" if use_rel else "absolute"
    dis = rel if use_rel else mi
    tau = measures[measure]["limit"]
    fit = img_ok & (dis <= tau) if use_rel else img_ok
    log(f"RULE: the relative measure stops {measures['relative']['stopped_melanomas']} of {int(mel_ok.sum())} melanomas "
        f"(allowed: {mel_ok.sum() // 2} or fewer) -> using the {measure} measure; conformal sets and cut-offs fitted on "
        f"{'lesions passing every check before them' if use_rel else 'lesions passing the image, outline and alignment checks (option 1)'}")
    n_cls = {c: int(((yc == c) & fit).sum()) for c in (0, 1)}
    q = {}
    for c, name in ((0, "benign"), (1, "melanoma")):
        s = np.sort(np.where(yc == 1, 1 - risk, risk)[fit & (yc == c)])
        kq = math.ceil((len(s) + 1) * (1 - ALPHA))
        q[name] = float(s[kq - 1]) if kq <= len(s) else None
    mel = np.sort(risk[fit & (yc == 1)])[::-1]
    need = math.ceil(SENS * len(mel))
    t1 = float(mel[need - 1])
    t2 = float(np.quantile(risk[fit & (yc == 0)], BENIGN_Q))
    t2 = max(t2, t1)
    log(f"conformal quantiles (alpha {ALPHA}) on {int(fit.sum()):,} lesions ({n_cls[1]} melanomas, {n_cls[0]:,} benign): "
        f"benign {q['benign']}, melanoma {q['melanoma']}")
    log(f"cut-offs on the same lesions: t1 {t1:.6f} ({need} of {len(mel)} melanomas at or above), t2 {t2:.6f}")

    # calibration summary (in-sample for the rules; reported as calibration, not as results)
    def conf_set(r):
        return [nm for nm, p in (("benign", 1 - r), ("melanoma", r)) if q[nm] is None or 1 - p <= q[nm]]

    sets = [conf_set(r) for r in risk]
    cat = np.where(risk < t1, "routine", np.where(risk < t2, "shortened", "specialist"))
    final_reasons = []
    for k in range(len(yc)):
        rs = [x for x in reasons.iloc[k].split(";") if x]
        if dis[k] > tau:
            rs.append("model_disagreement")
        if len(sets[k]) != 1:
            rs.append("ambiguous_prediction")
        final_reasons.append(rs)
    outcome = np.array(["no category" if rs else c for rs, c in zip(final_reasons, cat)])
    cal_out = cal[["lesion_id", "patient_id", "label"]].assign(risk=risk, mi=mi, relative_disagreement=rel, stage1=P1.mean(0), reasons=[";".join(r) for r in final_reasons],
                                                              outcome=outcome)
    cal_out.to_csv(out / "calibration_oof.csv", index=False)
    reason_counts = {r: int(sum(r in rs for rs in final_reasons)) for r in REASONS + ["model_disagreement", "ambiguous_prediction"]}
    table_by_label = {lab: {o: int(((outcome == o) & (yc == v)).sum()) for o in ("specialist", "shortened", "routine", "no category")}
                      for lab, v in (("melanoma", 1), ("benign", 0))}
    log("calibration outcome table (out-of-fold; in-sample for the cut-offs):")
    for lab, d in table_by_label.items():
        log(f"  {lab:8s}: " + ", ".join(f"{o} {n}" for o, n in d.items()))
    log("calibration referral reasons: " + ", ".join(f"{r} {n}" for r, n in reason_counts.items()))

    protocol_commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "training/v3/PROTOCOL.md"], cwd=REPO,
                                     capture_output=True, text=True).stdout.strip()
    frozen = dict(
        status="QUICK DRY RUN, not the frozen model" if a.quick else "frozen before any test lesion was scored",
        frozen_at=datetime.now().isoformat(timespec="seconds"), protocol="training/v3/PROTOCOL.md", protocol_commit=protocol_commit,
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__),
        data=dict(
            training=dict(lesions=int(len(tr_all)), scored=int(len(tr)), melanomas_scored=int(tr.label.sum()), patients_scored=int(tr.patient_id.nunique())),
            calibration=dict(lesions=int(len(cal_all)), scored=int(len(cal)), melanomas_scored=int(cal.label.sum()),
                             patients_scored=int(cal.patient_id.nunique()), passing_image_outline_alignment=int(img_ok.sum()),
                             used_for_conformal_and_cutoffs=int(fit.sum()), melanomas_used=n_cls[1]),
            scored_means="2 or more visits with a lesion found (Vyshnavi's lesion_features); others get no score and are referred"),
        stage1=dict(features=FEAT34, family=family, setting=setting, cv_auroc=float(best.loc[family, "cv_auroc"]),
                    best_per_family={f: dict(cv_auroc=float(best.loc[f, "cv_auroc"]), setting=json.loads(best.loc[f, "setting"])) for f in ORDER},
                    cv_table=cv_path.name if a.quick else "training/v3/cv_stage1.csv",
                    cv=f"{len(repeats)} x {K} patient-grouped folds (vyshnavi folds(), seeds {list(repeats)}); AUROC of pooled out-of-fold "
                       f"scores per repeat, mean over repeats", tie_break=f"within {TIE}: logistic, then boosting, then forest",
                    fixed=dict(class_weight="balanced", boosting=dict(min_samples_leaf=20, early_stopping=False),
                               forest=dict(n_estimators=300), logistic="median imputation + missing indicators + standardising"),
                    members=member_info),
        stage2=dict(file=s2_path.name, sha256=sha(s2_path), C=C2, class_weight=None, logit_clip=clip,
                    inputs=["logit(p_last)", "logit(p_max)", "logit(mean of the 5 stage-1 member probabilities)"],
                    cross_fit=f"{K} patient-grouped folds on scored calibration lesions (seed 0); scaler fitted inside each fold",
                    refit="all scored calibration lesions", parity_max_abs_diff=s2_diff),
        risk="stage 2 applied to the mean stage-1 probability",
        disagreement=dict(measure=measure, limit=tau, both_measures=measures,
                          absolute="mutual information (bits) between the 5 final scores (each stage-1 member through stage 2)",
                          relative="mutual information / entropy of the mean of the 5 final scores",
                          rule="amendment of 23 Dec 2026: relative measure if it stops at most half of the calibration melanomas "
                               "reaching the check, otherwise the absolute measure with option 1",
                          fitted_on=f"{int(img_ok.sum())} scored calibration lesions passing the image, outline and alignment checks (out-of-fold)"),
        conformal=dict(alpha=ALPHA, score="1 - probability of the true outcome", quantiles=q, n=dict(benign=n_cls[0], melanoma=n_cls[1]),
                       rule="index ceil((n+1)(1-alpha)) of the sorted scores of each outcome"),
        thresholds=dict(t1=t1, t2=t2, t1_rule=f"largest cut-off with at least ceil({SENS} n) = {need} of {len(mel)} calibration melanomas at or above",
                        t2_rule=f"{BENIGN_Q} quantile (numpy, linear) of benign calibration scores; t2 = max(t2, t1)",
                        categories="risk < t1 routine monitoring; < t2 shortened interval; otherwise specialist referral"),
        safety_limits=lim,
        calibration_summary=dict(outcome_by_label=table_by_label, reasons=reason_counts,
                                 note="out-of-fold calibration scores; in-sample for the disagreement limit, conformal quantiles and cut-offs"),
        parity=dict(stage1_max_abs_diff_train_and_calibration=worst, stage2_max_abs_diff=s2_diff,
                    test_rows="checked when the test set is scored, after approval"),
        interpretations=[
            "Safety checks are applied to every visit of a lesion (v3 uses every visit for its features).",
            "Stage 2 is fitted on all scored calibration lesions; the safety checks select the lesions for the rules, not for stage 2.",
            "Stage 2 is unweighted (no class weights), so its output is a calibrated probability.",
            "Order of the rules: disagreement limit on lesions passing the image/outline/alignment checks; conformal quantiles "
            "and cut-offs on those that also pass the disagreement check (relative measure) or on all lesions reaching the "
            "disagreement check (absolute measure, option 1). The conformal set itself does not select lesions for the cut-offs.",
            "Model outputs are named benign / melanoma here; the website mapping is decided in the adapter step.",
            f"Logits are clipped at {clip} (Vyshnavi's features keep her own 1e-5 clip inside logit_change_per_year, which stage 1 does not use).",
        ],
        model_files=dict(folder="training/data/v3/model (git-ignored)", files=[m["file"] for m in member_info] + [s2_path.name]),
        run_minutes=round((time.time() - t_start) / 60, 1),
    )
    frozen_path.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    stop.set()
    log.header("TRAINING SUMMARY")
    log(f"chosen stage 1: {family} ({label(setting)}), CV AUROC {best.loc[family, 'cv_auroc']:.4f}")
    log(f"t1 {t1:.6f}  t2 {t2:.6f}  disagreement limit {tau:.6f}  conformal benign {q['benign']} melanoma {q['melanoma']}")
    log(f"parity numpy vs scikit-learn: stage 1 {worst:.2e}, stage 2 {s2_diff:.2e}")
    log(f"written: {frozen_path}  and model files in {out}")
    log(f"total time {(time.time() - t_start) / 60:.1f} min. No test lesion was read.")


if __name__ == "__main__":
    main()
