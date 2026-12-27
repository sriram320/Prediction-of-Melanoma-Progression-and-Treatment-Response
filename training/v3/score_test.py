"""Scores the 1,883 test lesions ONCE with the frozen model v3 (training/v3/frozen.json). Nothing frozen is changed.

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/score_test.py

Order (PROTOCOL.md, sections e-g):
1. Check the model files against the SHA-256 in frozen.json; refuse to run if the scores file already exists.
2. "Change only" comparator (PROTOCOL b2/g), fitted on pool C with the same grid, cross-validation and tie-break as
   stage 1 but on the 22 change features, before any test lesion is read.
3. Parity on the test rows: the 5 stage-1 members are refitted with scikit-learn (same setting, resamples and seeds)
   and must match the frozen JSON members scored with numpy to 1e-9.
4. Score every test lesion: risk, the 5 final member scores, both disagreement measures, the checks, the conformal
   set and the category. Written to training/data/v3/test_scores_v3.csv. Metrics are computed by evaluate_test.py.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import WORK, Log  # noqa: E402
from features import FEAT34, folds, table  # noqa: E402
from train import GRID, K, MEMBERS, ORDER, REPEATS, TIE, bootstrap_rows, label, make  # noqa: E402

from app.longitudinal import tabular  # noqa: E402  (train.py put ml_service on the path)

MODEL = WORK / "model"
OUT = WORK / "test_scores_v3.csv"
CHANGE22 = [f for f in FEAT34 if not f.startswith("last_")]
assert len(CHANGE22) == 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearse", default="", help="scratch folder: run on CALIBRATION lesions as a stand-in, quick grid")
    a = ap.parse_args()
    global OUT
    split, grid, repeats = "test", GRID, REPEATS
    if a.rehearse:
        OUT, split, grid, repeats = Path(a.rehearse) / "rehearsal_scores.csv", "calibration", {f: g[:1] for f, g in GRID.items()}, REPEATS[:1]
    log = Log("score_rehearsal" if a.rehearse else "score_test")
    fz = json.loads((HERE / "frozen.json").read_text(encoding="utf-8"))
    if OUT.exists():
        log(f"STOPPED: {OUT} exists. The test set is scored once; delete nothing, report what is there.")
        sys.exit(1)

    log.header("STEP 1 of 4: FROZEN MODEL FILES")
    files = {m["file"]: m["sha256"] for m in fz["stage1"]["members"]} | {fz["stage2"]["file"]: fz["stage2"]["sha256"]}
    for f, h in files.items():
        got = hashlib.sha256((MODEL / f).read_bytes()).hexdigest()
        if got != h:
            log(f"STOPPED: {f} does not match frozen.json")
            sys.exit(1)
    log(f"all {len(files)} model files match frozen.json (frozen at {fz['frozen_at']}, protocol commit {fz['protocol_commit'][:7]})")
    members = [json.loads((MODEL / m["file"]).read_text()) for m in fz["stage1"]["members"]]
    s2 = json.loads((MODEL / fz["stage2"]["file"]).read_text())

    log.header("STEP 2 of 4: 'CHANGE ONLY' COMPARATOR ON POOL C (22 change features, before reading test lesions)")
    tr = table({"train"}, safety=False)
    tr = tr[tr.scored].reset_index(drop=True)
    X, y, g = tr[CHANGE22].to_numpy(float), tr.label.to_numpy(int), tr.patient_id.to_numpy()
    fold_of = {r: folds(g, y, K, seed=r) for r in repeats}
    rows, t0 = [], time.time()
    for fam in ORDER:
        for s in grid[fam]:
            aucs = []
            for r in repeats:
                oof = np.zeros(len(y))
                for k in range(K):
                    trn, val = fold_of[r] != k, fold_of[r] == k
                    oof[val] = make(fam, s).fit(X[trn], y[trn]).predict_proba(X[val])[:, 1]
                aucs.append(roc_auc_score(y, oof))
            rows.append(dict(family=fam, setting=json.dumps(s), cv_auroc=float(np.mean(aucs))))
            log(f"change only: model {fam} | setting {label(s)} | cross-validation AUROC {np.mean(aucs):.4f}")
    cv = pd.DataFrame(rows)
    cv.to_csv((Path(a.rehearse) / "cv_change_only.csv") if a.rehearse else (HERE / "cv_change_only.csv"), index=False)
    best = cv.loc[cv.groupby("family").cv_auroc.idxmax()].set_index("family")
    fam = next(f for f in ORDER if best.loc[f, "cv_auroc"] >= best.cv_auroc.max() - TIE)
    setting = json.loads(best.loc[fam, "setting"])
    change_model = make(fam, setting).fit(X, y)
    log(f"change only CHOSEN: {fam} ({label(setting)}), CV AUROC {best.loc[fam, 'cv_auroc']:.4f} ({(time.time() - t0) / 60:.1f} min)")

    log.header("STEP 3 of 4: READ TEST LESIONS; PARITY OF THE FROZEN MEMBERS ON THE TEST ROWS")
    te = table({split}, safety=True)
    log(f"test: {len(te):,} lesions, {int(te.scored.sum()):,} scored (2+ visits with a lesion found), "
        f"{int(te[te.scored].label.sum())} melanomas scored")
    Xt = te[FEAT34].to_numpy(float)
    Xtr = tr[FEAT34].to_numpy(float)
    st = fz["stage1"]
    worst = 0.0
    for i, d in enumerate(members):
        idx = bootstrap_rows(g, seed=i)
        m = make(st["family"], st["setting"], seed=i).fit(Xtr[idx], y[idx])
        diff = float(np.max(np.abs(tabular.member_proba(d, Xt) - m.predict_proba(Xt)[:, 1])))
        worst = max(worst, diff)
        log(f"parity: member {i + 1}/{MEMBERS} refitted with scikit-learn vs frozen JSON with numpy, test rows: max difference {diff:.2e}")
    if worst > 1e-9:
        log(f"STOPPED: parity {worst:.2e} > 1e-9 on test rows. No score was written.")
        sys.exit(1)

    log.header("STEP 4 of 4: SCORE EVERY TEST LESION ONCE")
    sc = te.scored.to_numpy()
    risk = np.full(len(te), np.nan)
    stage1 = np.full(len(te), np.nan)
    mi = np.full(len(te), np.nan)
    rel = np.full(len(te), np.nan)
    change = np.full(len(te), np.nan)
    P1 = tabular.stage1(members, Xt[sc])
    pl, pm = te.p_last.to_numpy(float)[sc], te.p_max.to_numpy(float)[sc]
    risk[sc] = tabular.stage2(s2, pl, pm, P1.mean(0))
    finals = np.stack([tabular.stage2(s2, pl, pm, p) for p in P1])
    stage1[sc], mi[sc], rel[sc] = P1.mean(0), tabular.mutual_information(finals), tabular.relative_disagreement(finals)
    change[sc] = change_model.predict_proba(te[CHANGE22].to_numpy(float)[sc])[:, 1]

    dis = fz["disagreement"]
    q, th = fz["conformal"]["quantiles"], fz["thresholds"]
    tau = dis["limit"]
    tau_abs = dis["both_measures"]["absolute"]["limit"]
    out = []
    for k in range(len(te)):
        rs = [r for r in str(te.reasons.iloc[k] or "").split(";") if r and r != "nan"]
        row = dict(risk=risk[k], stage1=stage1[k], p_last=te.p_last.iloc[k] if sc[k] else np.nan, change_only=change[k],
                   mi=mi[k], relative_disagreement=rel[k])
        if not sc[k]:
            rs = rs or ["not_scored"]
            row.update(conformal_set="", category_no_checks="", would_stop_absolute=False)
        else:
            r = risk[k]
            cset = [nm for nm, p in (("benign", 1 - r), ("melanoma", r)) if 1 - p <= q[nm]]
            if (rel[k] if dis["measure"] == "relative" else mi[k]) > tau:
                rs.append("model_disagreement")
            if len(cset) != 1:
                rs.append("ambiguous_prediction")
            cat = "routine" if r < th["t1"] else "shortened" if r < th["t2"] else "specialist"
            row.update(conformal_set="+".join(cset), category_no_checks=cat, would_stop_absolute=bool(mi[k] > tau_abs))
        row.update(reasons=";".join(rs), outcome="no category" if rs else row["category_no_checks"])
        out.append(row)
    res = pd.concat([te[["lesion_id", "patient_id", "label", "visits", "scored"]].reset_index(drop=True), pd.DataFrame(out)], axis=1)
    res.to_csv(OUT, index=False)
    log(f"wrote {OUT} ({len(res):,} lesions). Metrics: evaluate_test.py. Parity on test rows {worst:.2e}.")
    log(f"change-only comparator: {fam} ({label(setting)}); its cross-validation table is training/v3/cv_change_only.csv")
    (OUT.parent / ("rehearsal.json" if a.rehearse else "test_scores_v3.json")).write_text(json.dumps(dict(change_only=dict(family=fam, setting=setting, cv_auroc=float(best.loc[fam, "cv_auroc"])),
                                                              parity_test_rows=worst, scored_at=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))


if __name__ == "__main__":
    main()
