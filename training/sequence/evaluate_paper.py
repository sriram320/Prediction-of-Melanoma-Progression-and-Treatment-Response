"""Evaluates the SAVED sequence model (0.1.0) and writes the one results file the paper cites. Nothing is trained or changed.

  D:/ml-venv/Scripts/python training/sequence/evaluate_paper.py --check   # compare with the audit, write nothing
  D:/ml-venv/Scripts/python training/sequence/evaluate_paper.py           # the same + tests -> results/paper_YYYY-MM-DD/

The script stops without writing anything if a value differs from the audit of 2026-12-13 (AUDIT below) or if the git
working tree is not clean. Every metric is computed in the Python that runs this file. Only the automated tests run in
backend/.venv, because they need the website's packages; they give a test count, never a metric. The backend tests also
need DATABASE_URL to point at a running PostgreSQL.

Decisions made for the paper, AFTER the model was trained and its test scores were known:
  * Single-visit cut-off. The single-image classifier has no referral cut-off of its own for this task. Its melanoma
    probability is calibrated with a logistic regression on the validation lesions, and the cut-off is the 95th
    percentile of the validation lesions that did not progress: the rule train_sequence.py uses for t2. Test data are
    not used, but the rule was chosen after the fact and the paper must say so.
  * Safety counts are given twice: 'model_only' (conformal set + ensemble disagreement) and 'all_checks' (also glare,
    blur, unfamiliar image, failed alignment). The paper uses 'all_checks', which is closer to what the website does.
"""
import argparse
import ast
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import train_sequence as T  # imported, never edited: the same scenario draws, statistics and bootstrap
from app.longitudinal.decision import SequenceModel
from app.longitudinal.vision import Vision
from common import ML, MODEL_DIR, REPO, SEED, WORK

PAPER_COUNTS = "all_checks"
MIN_MASK_CONFIDENCE = 0.85  # backend/app/core/config.py: trained_model_min_mask_confidence
SEQ, CHANGE, SINGLE, GROWTH = ("Sequence model (GRU ensemble)", "Change features only (logistic regression)",
                               "Single image: classifier on the latest visit", "Simple rule: area growth")
# value reported in the audit of 2026-12-13 and the number of decimals it was reported with
AUDIT = {
    "sequence.auroc": (0.9605984299, 10), "change_features.auroc": (0.9046561003, 10),
    "growth_rule.auroc": (0.7430997877, 10), "single_visit.auroc": (0.6837258678, 10),
    "conformal.coverage": (0.8481927711, 10),
    "sequence.auprc": (0.950, 3), "sequence.brier": (0.076, 3), "sequence.ece": (0.050, 3),
    "sequence.sensitivity": (0.854, 3), "sequence.specificity": (0.919, 3), "sequence.precision": (0.865, 3),
    "sequence.f1": (0.859, 3),
    "single_visit.auprc": (0.585, 3), "single_visit.brier": (0.217, 3), "single_visit.ece": (0.060, 3),
    "single_visit.sensitivity": (0.287, 3), "single_visit.specificity": (0.903, 3),
    "single_visit.precision": (0.643, 3), "single_visit.f1": (0.396, 3),
    "sequence.ci_low": (0.942, 3), "sequence.ci_high": (0.977, 3),
    "changing.total": (61, 0), "changing.specialist": (45, 0), "changing.routine": (0, 0), "changing.no_category": (16, 0),
    "changing.no_category_model_only": (4, 0),
    "unchanged.total": (17, 0), "unchanged.routine": (6, 0), "unchanged.routine_model_only": (10, 0),
    "lesions": (415, 0), "progressed": (157, 0), "non_skin.referred": (39, 0), "non_skin.total": (39, 0)}


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def line_of(path, text):
    """'file:line' of the only line that contains text, so the references in the results cannot go stale."""
    hits = [i for i, row in enumerate((REPO / path).read_text(encoding="utf-8").splitlines(), 1) if text in row]
    assert len(hits) == 1, (path, text, hits)
    return f"{path}:{hits[0]}"


def classification(y, p, cut):
    flag = p >= cut
    tp, fn = int((flag & (y == 1)).sum()), int((~flag & (y == 1)).sum())
    fp, tn = int((flag & (y == 0)).sum()), int((~flag & (y == 0)).sum())
    sens, prec = tp / (tp + fn), tp / (tp + fp)
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": float(((p - y) ** 2).mean()),
            "ece": T.ece(y, p), "sensitivity": sens, "specificity": tn / (tn + fp), "precision": prec,
            "f1": 2 * prec * sens / (prec + sens)}, {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def log_odds(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))[:, None]


def non_skin(checks):
    """The 39 pictures of the automatic test, through the image checks of adapters/longitudinal.py (_image_reasons) and
    the backend's outline check. One check is enough: each refers the lesion whatever the later visits show."""
    test_file = REPO / "ml_service" / "tests" / "test_longitudinal.py"
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "unusual_pictures")
    scope = {"np": np}
    exec(compile(ast.Module([fn], []), str(test_file), "exec"), scope)  # the test's own picture generator
    vision, rows = Vision(MODEL_DIR), []
    for picture in scope["unusual_pictures"]():
        a = vision.analyse(picture)
        confidence = a.mask_confidence if a.mask.sum() >= 30 else 0.0
        rows.append({"low_image_quality": a.sharpness < checks["sharpness_min"] or a.glare > checks["glare_max"],
                     "out_of_distribution": vision.ood_distance(a.embedding) > vision.tau_ood,
                     "no_lesion_found": a.mask.sum() < 30, "weak_outline": confidence < MIN_MASK_CONFIDENCE})
    rows = pd.DataFrame(rows).astype(bool)
    return {"total": len(rows), "referred": int(rows.any(axis=1).sum()),
            "referred_without_outline_confidence_check": int(rows.drop(columns="weak_outline").any(axis=1).sum()),
            "by_check": {k: int(v) for k, v in rows.sum().items()}}


def compute():
    data, model = T.Visits(str(WORK / "visits.npz")), SequenceModel(MODEL_DIR)
    df, meta = data.df, model.meta
    month, logit = df.month.to_numpy(), df.logit.to_numpy()

    def scenario(split, seeds):  # as fixed() in train_sequence.py
        s = [x for k in seeds for x in data.draw(split, np.random.default_rng(10_000 + k))]
        return s, np.array([x["y"] for x in s])

    def decide(samples):
        return [model.predict(data.emb[s["rows"]], logit[s["rows"]], data.feats[s["rows"]],
                              month[s["rows"]] - month[s["rows"][0]])[0] for s in samples]

    latest = lambda samples: df.p_mel.to_numpy()[[s["rows"][-1] for s in samples]]  # noqa: E731
    test, y = scenario("test", [0])
    val, vy = scenario("val", range(4))
    train, ty = scenario("train", range(3))
    decisions = decide(test)
    p = np.array([d.risk for d in decisions])
    t2 = meta["thresholds"]["t2"]

    # the saved cut-off must be the one the validation lesions give
    vp = np.array([d.risk for d in decide(val)])
    t2_again = float(np.quantile(vp[vy == 0], 0.95))

    cal = LogisticRegression().fit(log_odds(latest(val)), vy)
    single_val = cal.predict_proba(log_odds(latest(val)))[:, 1]
    single = cal.predict_proba(log_odds(latest(test)))[:, 1]
    single_cut = float(np.quantile(single_val[vy == 0], 0.95))  # chosen after the fact, see the file header

    sc = StandardScaler().fit(T.change_table(data, train))
    lr = LogisticRegression(C=0.03, max_iter=5000, class_weight="balanced").fit(sc.transform(T.change_table(data, train)), ty)
    change = lr.decision_function(sc.transform(T.change_table(data, test)))
    growth = T.growth(data, test)
    raw_single = logit[[s["rows"][-1] for s in test]]
    ci, _ = T.boot(y, p, change, raw_single, growth)

    seq, seq_counts = classification(y, p, t2)
    one, one_counts = classification(y, single, single_cut)
    one["auroc"], one["auprc"] = roc_auc_score(y, raw_single), average_precision_score(y, raw_single)

    # ---- what the website would do
    checks, tau_ood = meta["image_checks"], json.loads((MODEL_DIR / "classifier.json").read_text(encoding="utf-8"))["ood"]["tau_ood"]
    flagged = {"glare": df.glare > checks["glare_max"], "blur": df.sharpness < checks["sharpness_min"],
               "unfamiliar_image": df.ood > tau_ood, "failed_alignment": ~df.reg_ok.astype(bool)}
    hit = {k: np.array([bool(v.to_numpy()[s["rows"]].any()) for s in test]) for k, v in flagged.items()}
    any_hit = np.any(list(hit.values()), axis=0)
    mel, prog = (np.array([s[k] for s in test]) == 1 for k in ("melanoma", "progress"))
    own = np.array([d.category or "no_category" for d in decisions])
    outcome = {"model_only": own, "all_checks": np.where(any_hit, "no_category", own)}
    names = ["specialist_referral", "shortened_interval", "routine_monitoring", "no_category"]
    safety = {how: {who: {"total": int(m.sum()), **{n: int((o[m] == n).sum()) for n in names}}
                    for who, m in (("melanoma_changing", mel & prog), ("melanoma_no_visible_change", mel & ~prog),
                                   ("benign_suspicious_change", ~mel & prog), ("benign_no_suspicious_change", ~mel & ~prog),
                                   ("all_lesions", np.ones(len(y), bool)))} for how, o in outcome.items()}

    # ---- who is in which split
    index = pd.read_csv(WORK / "index.csv")
    used = set(data.lesions.image_id)
    parts = {s: g for s, g in index[index.image_id.isin(used)].groupby("split")}
    ids = [s["image_id"] for s in test]
    groups = index.set_index("image_id").group[ids]
    splits17 = pd.read_csv(ML / "splits" / "isic2017_splits.csv")
    train17 = splits17[splits17.split == "train"]
    g17 = groups.str.removeprefix("17:")
    truth = ["progressed" if v else "stable" for v in y]
    per_lesion = pd.read_csv(MODEL_DIR / "sequence_test_per_lesion.csv")
    split_check = {
        "test_lesions_evaluated": len(y), "unique_image_ids": len(set(ids)), "all_from_test_split": bool((data.lesions.set_index("image_id").split[ids] == "test").all()),
        "distinct_near_duplicate_groups": int(groups.nunique()),
        "test_images_chosen": int((index.split == "test").sum()), "test_images_with_usable_outline": int(len(parts["test"])),
        "overlap_by_image_id": {s: len(set(ids) & set(parts[s].image_id)) for s in ("train", "val", "cal")},
        "overlap_by_lesion_or_patient_group": {s: len(set(groups) & set(parts[s].group)) for s in ("train", "val", "cal")},
        "overlap_with_isic2017_training_split_of_the_image_models": {
            "by_image_id": len(set(ids) & set(train17.image_id)), "by_group": len(set(g17) & set(train17.group))},
        "lesions_used": {s: int(len(g)) for s, g in parts.items()},
        "test_lesions_where_a_visit_without_outline_was_left_out_of_the_pool": int(sum(
            not df.measured.to_numpy()[data.seq[s["image_id"], "prog" if s["progress"] else "calm"]].all() for s in test))}

    values = {
        **{f"sequence.{k}": v for k, v in seq.items()}, "sequence.ci_low": ci[0][0], "sequence.ci_high": ci[0][1],
        **{f"single_visit.{k}": v for k, v in one.items()}, "change_features.auroc": roc_auc_score(y, change),
        "growth_rule.auroc": roc_auc_score(y, growth),
        "conformal.coverage": float(np.mean([t in d.conformal_set for d, t in zip(decisions, truth)]))}
    pictures = non_skin(checks)
    a, m = safety["all_checks"], safety["model_only"]
    counts = {
        "lesions": len(y), "progressed": int(y.sum()), "changing.total": a["melanoma_changing"]["total"],
        "changing.specialist": a["melanoma_changing"]["specialist_referral"], "changing.routine": a["melanoma_changing"]["routine_monitoring"],
        "changing.no_category": a["melanoma_changing"]["no_category"], "changing.no_category_model_only": m["melanoma_changing"]["no_category"],
        "unchanged.total": a["melanoma_no_visible_change"]["total"], "unchanged.routine": a["melanoma_no_visible_change"]["routine_monitoring"],
        "unchanged.routine_model_only": m["melanoma_no_visible_change"]["routine_monitoring"],
        "non_skin.referred": pictures["referred"], "non_skin.total": pictures["total"]}
    saved = meta["metrics_test"]
    compared = [("sequence.auroc", saved["table"][SEQ]["auroc"]), ("sequence.auprc", saved["table"][SEQ]["auprc"]),
                ("sequence.ci_low", saved["table"][SEQ]["lo"]), ("sequence.ci_high", saved["table"][SEQ]["hi"]),
                ("single_visit.auroc", saved["table"][SINGLE]["auroc"]), ("single_visit.auprc", saved["table"][SINGLE]["auprc"]),
                ("change_features.auroc", saved["table"][CHANGE]["auroc"]), ("growth_rule.auroc", saved["table"][GROWTH]["auroc"]),
                ("sequence.ece", saved["ece"]), ("conformal.coverage", saved["conformal_coverage"])]
    diffs = [f"{k}: audit {v}, now {round({**values, **counts}[k], d)}" for k, (v, d) in AUDIT.items()
             if round({**values, **counts}[k], d) != v]
    diffs += [f"{k}: saved sequence.json {v!r}, now {values[k]!r}" for k, v in compared if abs(values[k] - v) > 1e-6]
    if abs(t2_again - t2) > 1e-6:
        diffs.append(f"cut-off t2: saved {t2!r}, from validation {t2_again!r}")
    if ids != list(per_lesion.image_id) or np.abs(p - per_lesion.p).max() > 1e-6:
        diffs.append("risk per lesion differs from sequence_test_per_lesion.csv")
    cuts = {"sequence_t2": t2, "sequence_t2_recomputed_from_validation": t2_again, "sequence_t1": meta["thresholds"]["t1"],
            "single_visit_calibrated": single_cut, "validation_samples": len(vy), "validation_lesions": len({s["image_id"] for s in val}),
            "validation_samples_not_progressed": int((vy == 0).sum())}
    return dict(values=values, counts=counts, confusion={"sequence": seq_counts, "single_visit": one_counts}, safety=safety,
                check_hits={k: int(v.sum()) for k, v in hit.items()}, non_skin=pictures, splits=split_check, cutoffs=cuts,
                diffs=diffs, n_compared=len(AUDIT) + len(compared) + 2)


# ------------------------------------------------------------------ tests, environment
def run_tests():
    """Both suites in backend/.venv. Only the summary line is kept (no paths or connection details)."""
    py, out = REPO / "backend" / ".venv" / "Scripts" / "python.exe", {}
    for name in ("ml_service", "backend"):
        r = subprocess.run([str(py), "-m", "pytest", "-q"], cwd=REPO / name, capture_output=True, text=True)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "no output"
        n = {k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", last)) else 0 for k in ("passed", "failed", "error", "skipped")}
        out[name] = {**n, "summary": last, "exit_code": r.returncode}
    code = "import numpy, sys; print(sys.version.split()[0], numpy.__version__)"
    version = subprocess.run([str(py), "-c", code], capture_output=True, text=True).stdout.split()
    out["environment"] = {"venv": "backend/.venv", "python": version[0], "numpy": version[1]}
    out["passed"] = sum(out[k]["passed"] for k in ("ml_service", "backend"))
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    versions = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions()}
    main_libs = ("numpy", "scipy", "scikit-learn", "scikit-image", "shap", "pandas", "torch", "onnxruntime", "opencv-python-headless")
    return {"venv": "D:/ml-venv" if Path(sys.prefix).as_posix().lower() == "d:/ml-venv" else "other",
            "python": sys.version.split()[0], "os": platform.platform(),
            "main_libraries": {k: versions.get(k, "not installed") for k in main_libs},
            "all_libraries": dict(sorted(versions.items()))}


# ------------------------------------------------------------------ output
def report(r, tests, env, commit):
    n, v = r["counts"]["lesions"], r["values"]

    def cell(key, decimals=3, unit="lesions", count=n):
        return {"value": v[key], "printed": f"{v[key]:.{decimals}f}", "decimals": decimals, "n": count, "unit": unit}

    metrics = ("auroc", "auprc", "brier", "ece", "sensitivity", "specificity", "precision", "f1")
    ts, gi = "training/sequence/train_sequence.py", ".gitignore"
    return {
        "what": "MelanoTrack sequence model 0.1.0 on SIMULATED follow-up of public ISIC images. Not clinical performance. "
                "Not the Week 14 gradient-boosted model, whose code is not in this repository.",
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "code_commit": commit,
        "command": "D:/ml-venv/Scripts/python training/sequence/evaluate_paper.py",
        "reproduced": {"values_compared": r["n_compared"], "differences": r["diffs"]},
        "environment": env,
        "working_tree": {"clean": True, "listed_exception": {
            "files": "5 personal documents kept on the laptop only: the folder 'Phase 1 Eval Document/' (4 files) and 'Week_11_Major_Project.pdf'",
            "reason": "They contain student numbers, and some contain email addresses. No code uses them.", "ignored_at": line_of(gi, "Phase 1 Eval Document/")}},
        "seeds": {"base": {"value": SEED, "at": line_of("training/sequence/common.py", "SEED = 0")},
                  "networks": {"value": list(range(T.MEMBERS)), "at": [line_of(ts, "torch.manual_seed(seed)"), line_of(ts, "members = [train_member(k,")],
                               "note": "used when the saved model was trained; not used in this evaluation"},
                  "bootstrap": {"value": SEED, "samples": 2000, "at": [line_of(ts, "def boot(y, *scores, n=2000)"), line_of(ts, "rng = np.random.default_rng(SEED)")]},
                  "test_scenario": {"value": 10000, "at": line_of(ts, "data.draw(split, np.random.default_rng(10_000 + k))")}},
        "a_sequence_model": {**{k: cell(f"sequence.{k}") for k in metrics}, "confusion": r["confusion"]["sequence"], "cutoff": r["cutoffs"]["sequence_t2"]},
        "b_single_visit_model": {**{k: cell(f"single_visit.{k}") for k in metrics}, "confusion": r["confusion"]["single_visit"],
                                 "cutoff": r["cutoffs"]["single_visit_calibrated"],
                                 "cutoff_note": "This model has no referral cut-off of its own. Its score was calibrated on validation lesions and the cut-off set with the "
                                                "same 95 % validation rule as t2. The rule was chosen AFTER THE FACT; the paper must say so.",
                                 "cutoff_set_at": line_of("training/sequence/evaluate_paper.py", "single_cut = " + "float(")},
        "c_growth_rule": {"auroc": cell("growth_rule.auroc")},
        "d_conformal": {"coverage": cell("conformal.coverage"), "target": 0.90,
                        "note": "One prediction per lesion, from all its visits: the unit is lesions, not visits. The target is missed."},
        "e_bootstrap_ci": {"low": cell("sequence.ci_low"), "high": cell("sequence.ci_high"), "level": 0.95, "samples": 2000,
                           "resampled_unit": "lesion image"},
        "f_safety": {"paper_uses": PAPER_COUNTS, "all_checks": r["safety"]["all_checks"], "model_only": r["safety"]["model_only"],
                     "share_without_category": {k: {"value": s["all_lesions"]["no_category"] / n, "printed": f"{100 * s['all_lesions']['no_category'] / n:.1f} %",
                                                    "decimals": 1, "count": s["all_lesions"]["no_category"], "n": n} for k, s in r["safety"].items()},
                     "lesions_hit_by_each_extra_check": r["check_hits"],
                     "note": "model_only = conformal set + ensemble disagreement. all_checks adds glare, blur, unfamiliar image and failed alignment. "
                             "The website also refers weak outlines (confidence below 0.85); that confidence was not stored for the simulated visits, "
                             "so it is not counted here.",
                     "non_skin_pictures": r["non_skin"]},
        "g_tests": tests,
        "checks": {"splits": r["splits"], "cutoff": {**r["cutoffs"], "chosen_on": "validation", "set_at": line_of(ts, "t2 = float(np.quantile(vp[val_y == 0], 0.95))")}},
        "inputs_sha256": {**{f"ml_service/models/melanotrack-longitudinal/0.1.0/{f}": sha256(MODEL_DIR / f) for f in (
            "segmentation.onnx", "classifier.onnx", "classifier.json", "classifier_ood.npz", "sequence.onnx", "sequence.json", "sequence_preprocess.npz")},
            "training/data/sequence/visits.npz": sha256(WORK / "visits.npz"), "training/data/sequence/index.csv": sha256(WORK / "index.csv")},
        "limitations": [
            "Follow-up visits are simulated; only the latest photo of each lesion is real.",
            "ISIC 2017 has no lesion or patient ids. Overlap is checked by image id and near-duplicate group; overlap of patients cannot be ruled out.",
            "The image models also trained on ISIC 2018-2020. Copies of ISIC 2017 images were removed from those sets when they were trained "
            "(notebooks 01 and 02); that removal was not checked again here.",
            f"The {n} test images form {r['splits']['distinct_near_duplicate_groups']} near-duplicate groups. The bootstrap resamples images, so the interval may be slightly narrow.",
            "The model's own test scores were already known when the single-visit cut-off rule was chosen."]}


def markdown(d):
    a, b, f, s = d["a_sequence_model"], d["b_single_visit_model"], d["f_safety"], d["checks"]["splits"]
    label = {"auroc": "AUROC", "auprc": "AUPRC", "brier": "Brier score", "ece": "Calibration error (ECE, 10 bins)", "sensitivity": "Sensitivity",
             "specificity": "Specificity", "precision": "Precision", "f1": "F1"}
    rows = [f"| {t} | {a[k]['printed']} | {b[k]['printed']} |" for k, t in label.items()]
    who = {"melanoma_changing": "Melanoma, changing", "melanoma_no_visible_change": "Melanoma, no visible change",
           "benign_suspicious_change": "Benign, suspicious change", "benign_no_suspicious_change": "Benign, no suspicious change", "all_lesions": "All lesions"}

    def outcomes(how):
        head = "| Lesions | Total | Specialist | Shortened interval | Routine | No category |\n|---|---|---|---|---|---|\n"
        return head + "\n".join(f"| {t} | {x['total']} | {x['specialist_referral']} | {x['shortened_interval']} | {x['routine_monitoring']} | {x['no_category']} |"
                                for k, t in who.items() for x in [f[how][k]])

    share, pic, env, t, cut = f["share_without_category"], f["non_skin_pictures"], d["environment"], d["g_tests"], d["checks"]["cutoff"]
    ov = s["overlap_by_lesion_or_patient_group"]
    return f"""# MelanoTrack results for the paper

{d['what']}

- Created {d['created']} with code at commit `{d['code_commit']}`
- Command: `{d['command']}`
- Compared with the audit and the saved model: {d['reproduced']['values_compared']} checks, {len(d['reproduced']['differences'])} differences
- Full-precision values are in `results.json`. Printed metrics have 3 decimals.

## a, b. Sequence model and single-visit model ({a['auroc']['n']} test lesions, {a['confusion']['tp'] + a['confusion']['fn']} progressed)

| Metric | Sequence model | Single visit |
|---|---|---|
{chr(10).join(rows)}
| Cut-off | {a['cutoff']:.4f} | {b['cutoff']:.4f} |
| TP / FN / FP / TN | {' / '.join(str(v) for v in a['confusion'].values())} | {' / '.join(str(v) for v in b['confusion'].values())} |

All {a['auroc']['n']} lesions are scored here, including those the safety checks would refer without a category.

**Single-visit cut-off:** {b['cutoff_note']} Set at `{b['cutoff_set_at']}`.

## c, d, e. Other values

| Value | Result | Based on |
|---|---|---|
| Growth rule AUROC | {d['c_growth_rule']['auroc']['printed']} | {a['auroc']['n']} lesions |
| Conformal coverage (target 0.90) | {d['d_conformal']['coverage']['printed']} | {a['auroc']['n']} lesions, one prediction each |
| Sequence model AUROC, 95 % CI | {d['e_bootstrap_ci']['low']['printed']} to {d['e_bootstrap_ci']['high']['printed']} | 2,000 bootstrap samples |

## f. Safety checks

**The paper uses the first table (all checks).**

With the photo and alignment checks ({share['all_checks']['printed']} without a category, {share['all_checks']['count']} of {share['all_checks']['n']}):

{outcomes('all_checks')}

With the model's own uncertainty checks only ({share['model_only']['printed']} without a category, {share['model_only']['count']} of {share['model_only']['n']}):

{outcomes('model_only')}

{f['note']}

Non-skin pictures: {pic['referred']} of {pic['total']} referred ({pic['referred_without_outline_confidence_check']} without the outline-confidence check).

## g. Automated tests

{t['passed']} passed: {t['ml_service']['passed']} in `ml_service`, {t['backend']['passed']} in `backend`; {t['ml_service']['failed'] + t['backend']['failed'] + t['ml_service']['error'] + t['backend']['error']} failed, {t['ml_service']['skipped'] + t['backend']['skipped']} skipped.

## Checks

- All {s['test_lesions_evaluated']} lesions come from the test split: {'yes' if s['all_from_test_split'] else 'NO'}. {s['test_images_chosen']} images were chosen, {s['test_images_with_usable_outline']} had a usable outline and {s['test_lesions_evaluated']} had at least two measured visits.
- Lesions shared with training / validation / calibration: {ov['train']} / {ov['val']} / {ov['cal']} (by image id and by near-duplicate or patient group).
- Shared with the ISIC 2017 images that trained the outline and image models: {s['overlap_with_isic2017_training_split_of_the_image_models']['by_group']}.
- The {s['test_lesions_evaluated']} images form {s['distinct_near_duplicate_groups']} distinct near-duplicate groups.
- The referral cut-off was chosen on **validation** data ({cut['validation_lesions']} lesions, 4 simulated follow-ups each) at `{cut['set_at']}`.

## Seeds

Base {d['seeds']['base']['value']} (`{d['seeds']['base']['at']}`); networks 0-4 (`{d['seeds']['networks']['at'][0]}`); bootstrap {d['seeds']['bootstrap']['value']}, 2,000 samples (`{d['seeds']['bootstrap']['at'][0]}`).

## Environment

- **All metrics:** `{env['venv']}`, Python {env['python']}, {', '.join(f'{k} {v}' for k, v in env['main_libraries'].items())}; {env['os']}. No metric comes from another environment.
- **Test count only:** `{t['environment']['venv']}`, Python {t['environment']['python']}, NumPy {t['environment']['numpy']}. The tests need the website's packages.
- **Working tree:** clean, with one listed exception: {d['working_tree']['listed_exception']['files']}. {d['working_tree']['listed_exception']['reason']}

## Limitations

{chr(10).join('- ' + x for x in d['limitations'])}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the audit only; write nothing")
    args = ap.parse_args()
    log = []

    def say(*a):
        line = " ".join(map(str, a))
        log.append(f"{dt.datetime.now():%H:%M:%S} {line}")
        print(line, flush=True)

    out = REPO / "results" / f"paper_{dt.date.today():%Y-%m-%d}"
    if not args.check:
        if dirty := git("status", "--porcelain"):
            raise SystemExit(f"STOPPED: the working tree is not clean.\n{dirty}")
        if out.exists():
            raise SystemExit(f"STOPPED: {out.relative_to(REPO)} already exists; results are never overwritten.")
    commit, env = git("rev-parse", "HEAD"), environment()
    if env["venv"] != "D:/ml-venv":
        raise SystemExit("STOPPED: run this with D:/ml-venv/Scripts/python, so that all numbers come from one environment.")
    say("commit", commit, "| python", env["python"], "| numpy", env["main_libraries"]["numpy"])
    r = compute()
    for k, v in {**r["values"], **r["counts"]}.items():
        say(f"{k:34s} {v:.10f}" if isinstance(v, float) else f"{k:34s} {v}")
    say("cut-offs", json.dumps(r["cutoffs"]))
    say("splits", json.dumps(r["splits"]))
    say("non-skin", json.dumps(r["non_skin"]))
    say("extra checks, lesions hit", json.dumps(r["check_hits"]))
    if r["diffs"]:
        say("STOPPED: these values do not match:", *("\n  " + d for d in r["diffs"]))
        raise SystemExit(1)
    say(r["n_compared"], "comparisons with the audit and the saved model: all match")
    if args.check:
        return
    say("running the automated tests")
    tests = run_tests()
    say("tests", json.dumps(tests))
    d = report(r, tests, env, commit)
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(d, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    (out / "results.md").write_text(markdown(d), encoding="utf-8", newline="\n")
    say("written to", out.relative_to(REPO).as_posix())
    (out / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    main()
