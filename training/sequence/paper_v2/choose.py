"""Paper v2: trains on the grouped split and makes every choice, using training, validation and calibration data only.

The test lesions are not in the file this script works on. train_sequence.py is used unchanged, but it always scores a
split called 'test' at the end; here that split is a copy of the calibration lesions (ids starting with DEV_), so the
test scores it prints mean nothing. They do not influence the model.

Choices, written to frozen.json (commit it before running evaluate_v2.py):
  * referral cut-offs t1 and t2: validation lesions, rules of train_sequence.py (unchanged)
  * single-visit cut-offs: validation lesions. The classifier's melanoma probability on the latest visit is calibrated
    with a logistic regression, then
      main   = 95th percentile of the lesions that did NOT progress (the rule of t2, about 95 % specificity)
      second = 5th percentile of the lesions that progressed (the rule of t1, about 95 % sensitivity)
    Both are reported whatever they give. 'second' shows the opposite trade-off with the only other rule the project uses.
  * conformal variant: calibration lesions, which no other choice uses. 'marginal' has one quantile, 'class_conditional'
    one per true class. 20 x 5-fold cross-validation inside the calibration lesions, groups kept together; the variant
    whose worse-covered class has the higher coverage is used. The quantiles are then fitted on all calibration lesions.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/choose.py
"""
import subprocess
import sys

import numpy as np
import pandas as pd
from lib import (DATA, FROZEN, MODEL_FILES, MODEL_V2, OUT, REPO, SPLIT_CSV, T, TARGET, TOLERANCE, Runner, covered, fit_conformal, git,
                 log_odds, save_json, set_size, sha256, text_sha256, regrouped_visits)
from sklearn.linear_model import LogisticRegression

VARIANTS = ("marginal", "class_conditional")


def dev_visits(split):
    """Grouped train/val/cal plus a stand-in 'test' split made of calibration lesions."""
    a = regrouped_visits(split, ["train", "val", "cal"])
    cal = a["split"] == "cal"
    copy = {k: v[cal] for k, v in a.items()}
    copy["image_id"] = np.char.add("DEV_", copy["image_id"])
    copy["split"] = np.full(cal.sum(), "test")
    return {k: np.concatenate([v, copy[k]]) for k, v in a.items()}


def single_visit(runner):
    s, y = runner.scenario("val", range(4))
    p = runner.p_mel[[x["rows"][-1] for x in s]]
    cal = LogisticRegression().fit(log_odds(p), y)
    q = cal.predict_proba(log_odds(p))[:, 1]
    return {"slope": float(cal.coef_[0, 0]), "intercept": float(cal.intercept_[0]),
            "main": float(np.quantile(q[y == 0], 0.95)), "second": float(np.quantile(q[y == 1], 0.05))}


def cross_validate(p, y, group, repeats=20, folds=5):
    rng, names, rows = np.random.default_rng(0), np.unique(group), []
    for _ in range(repeats):
        fold = dict(zip(rng.permutation(names), np.arange(len(names)) % folds))
        f = np.array([fold[g] for g in group])
        for variant in VARIANTS:
            hit, size = np.zeros(len(y), bool), np.zeros(len(y), int)
            for k in range(folds):
                q, out = fit_conformal(p[f != k], y[f != k], variant), f == k
                hit[out], size[out] = covered(p[out], y[out], q), set_size(p[out], q)
            rows.append(dict(variant=variant, overall=hit.mean(), stable=hit[y == 0].mean(), progressed=hit[y == 1].mean(),
                             one_outcome=(size == 1).mean()))
    return pd.DataFrame(rows).groupby("variant").mean()


def main():
    if FROZEN.exists():
        raise SystemExit("STOPPED: frozen.json exists; the choices are made once.")
    table = pd.read_csv(SPLIT_CSV)
    split, group = dict(zip(table.image_id, table.split_v2.fillna(""))), dict(zip(table.image_id, table.group))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "visits_dev.npz", **dev_visits(split))
    np.savez_compressed(DATA / "visits_grouped.npz", **regrouped_visits(split, ["train", "val", "cal", "test"]))  # opened by evaluate_v2.py only
    if MODEL_V2.exists():
        raise SystemExit("STOPPED: a v2 model exists already.")
    r = subprocess.run([sys.executable, str(REPO / "training" / "sequence" / "train_sequence.py"), "--visits", str(DATA / "visits_dev.npz"),
                        "--out", str(MODEL_V2)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = "\n".join(x for x in r.stdout.splitlines())
    (OUT / "training.log").write_text("NOTE: the 'test' split in this log is a copy of the calibration lesions, not the test set.\n" + log + "\n",
                                      encoding="utf-8", newline="\n")
    if r.returncode:
        raise SystemExit(f"STOPPED: training failed\n{r.stderr[-2000:]}")

    run = Runner(MODEL_V2, DATA / "visits_dev.npz")
    meta = run.model.meta
    vs, vy = run.scenario("val", range(4))
    vp = np.array([run.decide(s["rows"]).risk for s in vs])
    t = {"t1": float(np.quantile(vp[vy == 1], 0.05)), "t2": float(np.quantile(vp[vy == 0], 0.95))}
    t = {"t1": min(t.values()), "t2": max(t.values())}
    assert all(abs(t[k] - meta["thresholds"][k]) < 1e-6 for k in t), (t, meta["thresholds"])

    cs, cy = run.scenario("cal", [0])
    cp = np.array([run.decide(s["rows"]).risk for s in cs])
    cv = cross_validate(cp, cy, np.array([group[s["image_id"]] for s in cs]))
    worst = cv[["stable", "progressed"]].min(axis=1)
    chosen = "class_conditional" if worst["class_conditional"] > worst["marginal"] else "marginal"
    fitted = {v: fit_conformal(cp, cy, v) for v in VARIANTS}
    assert abs(fitted["marginal"]["stable"] - meta["conformal"]["q_hat"]) < 1e-6
    save_json(FROZEN, {
        "what": "Every choice of the paper v2 evaluation, made before its test run. See choose.py for the rules.",
        "code_commit_when_chosen": git("rev-parse", "HEAD"),
        "split": {"file": SPLIT_CSV.relative_to(REPO).as_posix(), "sha256": text_sha256(SPLIT_CSV)},
        "model": {"version": "paper_v2 (grouped split)", "sha256": {f: sha256(MODEL_V2 / f) for f in MODEL_FILES}},
        "visits_grouped_sha256": sha256(DATA / "visits_grouped.npz"),
        "thresholds": meta["thresholds"], "tau_mi": meta["tau_mi"],
        "single_visit": single_visit(run),
        "conformal": {"target": TARGET, "tolerance": TOLERANCE, "chosen": chosen, "quantiles": fitted, "calibration_lesions": len(cy),
                      "calibration_progressed": int(cy.sum()), "cross_validation": cv.to_dict(orient="index")},
        "outline_confidence_limit": 0.85,
        "test_scenario_seed": 10000, "bootstrap": {"seed": 0, "samples": 2000},
        "secondary_analysis": "All metrics again without the test lesions whose lesion or patient the image models saw (image_models_saw_group).",
        "conclusions_checked": ["sequence model beats single visit (95 % CI of the AUROC difference above 0)",
                                "sequence model beats the growth rule (same test)", "conformal coverage is below 0.88",
                                "no changing melanoma is marked routine"]})
    print(log.splitlines()[-1])
    print(cv.round(4).to_string(), "\nchosen:", chosen, fitted, "\n", meta["thresholds"], single_visit(run))


if __name__ == "__main__":
    main()
