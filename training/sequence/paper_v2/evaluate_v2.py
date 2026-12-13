"""Paper v2: the single test run. Uses frozen.json as committed, changes nothing and writes results.json and results.md.

It stops before opening the test lesions if the working tree is not clean, frozen.json is not committed, a model, split
or visits file differs from the frozen checksums, an outline confidence is missing, or results.json already exists. It
stops without writing results if the v0.1.0 numbers of results/paper_2026-12-13 do not come out again.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/evaluate_v2.py
  D:/ml-venv/Scripts/python training/sequence/paper_v2/evaluate_v2.py --rehearse   # calibration lesions as 'test', writes to training/data
"""
import argparse
import datetime as dt
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lib import (DATA, FROZEN, MIN_OUTLINE_CONFIDENCE, MIN_OUTLINE_PX, MODEL_DIR, MODEL_V2, OUT, REPO, SPLIT_CSV, T, TARGET, TOLERANCE,
                 V1_RESULTS, WORK, Runner, covered, fit_conformal, git, load_json, log_odds, metrics, save_json, set_size, sha256,
                 text_sha256, truth)
from sklearn.linear_model import LogisticRegression

NAMES = ("auroc", "auprc", "brier", "ece", "sensitivity", "specificity", "precision", "f1")
LABEL = dict(zip(NAMES, ("AUROC", "AUPRC", "Brier score", "Calibration error", "Sensitivity", "Specificity", "Precision", "F1")))
TRUTHS = ("melanoma, changing", "melanoma, no visible change", "benign, suspicious change", "benign, no suspicious change")
OUTCOMES = ("specialist_referral", "shortened_interval", "routine_monitoring", "no_category")


def check_frozen():
    if (OUT / "results.json").exists():
        raise SystemExit("STOPPED: the test run was already made (results.json exists).")
    if dirty := git("status", "--porcelain"):
        raise SystemExit(f"STOPPED: the working tree is not clean.\n{dirty}")
    if not git("ls-files", FROZEN.relative_to(REPO).as_posix()):
        raise SystemExit("STOPPED: frozen.json is not committed.")


def check_files(f):
    bad = [k for k, v in f["model"]["sha256"].items() if sha256(MODEL_V2 / k) != v]
    bad += ["split"] * (text_sha256(SPLIT_CSV) != f["split"]["sha256"])
    bad += ["visits_grouped.npz"] * (sha256(DATA / "visits_grouped.npz") != f["visits_grouped_sha256"])
    if bad:
        raise SystemExit(f"STOPPED: changed since the freeze: {bad}")


def outline_table(split):
    """{(image_id, version, t): (confidence, outline size)} from outline_confidence.py."""
    rows = [r for p in sorted((DATA / "confidence").glob(f"{split}_*.json")) for r in load_json(p)]
    return {(r["image_id"], r["version"], r["t"]): (r["confidence"], r["outline_px"]) for r in rows}


# ------------------------------------------------------------------ one version of the system on the test lesions
class System:
    def __init__(self, name, model_dir, visits, split, q, single, tau_ood):
        self.name, self.run, self.q, self.single_rule = name, Runner(model_dir, visits), q, single
        self.meta, self.split = self.run.model.meta, split
        self.samples, self.y = self.run.scenario(split, [0])
        self.decisions = [self.run.decide(s["rows"]) for s in self.samples]
        self.p = np.array([d.risk for d in self.decisions])
        latest = [s["rows"][-1] for s in self.samples]
        self.single_raw = self.run.logit[latest]  # the saved log-odds, as v0.1.0 ranks: recomputing them ties the scores below 1e-5
        self.single = 1 / (1 + np.exp(-(single["slope"] * log_odds(self.run.p_mel[latest])[:, 0] + single["intercept"])))
        self.growth, self.tau_ood = T.growth(self.run.data, self.samples), tau_ood
        self.ids = [s["image_id"] for s in self.samples]
        self.truth = np.array([truth(s) for s in self.samples])

    def scores(self, keep=None):
        m = np.ones(len(self.y), bool) if keep is None else keep
        y, t2 = self.y[m], self.meta["thresholds"]["t2"]
        seq, c = metrics(y, self.p[m], t2)
        ci, _ = T.boot(y, self.p[m], self.single_raw[m], self.growth[m])
        out = {"sequence": {**seq, "ci": list(ci[0]), "cutoff": t2, "confusion": c}, "n": int(m.sum()), "progressed": int(y.sum())}
        for which in ("main", "second"):
            one, c = metrics(y, self.single[m], self.single_rule[which], rank=self.single_raw[m])
            out[f"single_{which}"] = {**one, "ci": list(ci[1]), "cutoff": self.single_rule[which], "confusion": c}
        out["growth"] = {"auroc": float(T.roc_auc_score(y, self.growth[m])), "ci": list(ci[2])}
        out["difference_ci"] = {"sequence_minus_single": list(T.boot(y, self.p[m], self.single_raw[m])[1]),
                                "sequence_minus_growth": list(T.boot(y, self.p[m], self.growth[m])[1])}
        return out

    def coverage(self, q, keep=None):
        v = self.run.per_visit([s for s, k in zip(self.samples, np.ones(len(self.y), bool) if keep is None else keep) if k])
        v["hit"], v["one"] = covered(v.p.to_numpy(), v.y.to_numpy(), q), set_size(v.p.to_numpy(), q) == 1
        last = v[v["last"]]

        def part(d):
            return {"coverage": float(d.hit.mean()), "n": len(d), "one_outcome": float(d.one.mean())}

        def by(d, col):
            return {str(k): part(g) for k, g in d.groupby(col)}

        return {"per_lesion": part(last), "per_visit": part(v), "per_lesion_by_class": by(last, "y"), "per_visit_by_class": by(v, "y"),
                "per_visit_by_visit_number": by(v, "visit"), "per_lesion_by_truth": by(last, "truth"), "per_lesion_by_source": by(last, "source")}

    def safety(self, outline):
        """Outcome per lesion with the old checks (glare, blur, unfamiliar image, alignment) and with the outline checks added."""
        df, c = self.run.data.df, self.meta["image_checks"]
        kept, dropped = self.run.picks(self.split, 0)
        photo = ((df.glare > c["glare_max"]) | (df.sharpness < c["sharpness_min"]) | (df.ood > self.tau_ood) | ~df.reg_ok.astype(bool)).to_numpy()
        measured, ids, version, t = (df[k].to_numpy() for k in ("measured", "image_id", "version", "t"))
        t1, t2 = self.meta["thresholds"]["t1"], self.meta["thresholds"]["t2"]
        rows = []
        for o, d, what in zip(kept, self.decisions, self.truth):
            unsure = set_size(np.array([d.risk]), self.q)[0] != 1 or d.disagreement > self.meta["tau_mi"]
            category = "routine_monitoring" if d.risk < t1 else "shortened_interval" if d.risk < t2 else "specialist_referral"
            model_only = "no_category" if unsure else category
            old = "no_category" if photo[o["kept"]].any() else model_only
            seen = [outline[ids[r].removeprefix("DEV_"), version[r], int(t[r])] for r in o["rows"]]
            missing = any(px < MIN_OUTLINE_PX or not measured[r] for (_, px), r in zip(seen, o["rows"]))
            weak = any(conf < MIN_OUTLINE_CONFIDENCE for conf, _ in seen)
            rows.append(dict(image_id=o["image_id"], truth=what, model_only=model_only, old=old, missing_outline=missing, weak_outline=weak,
                             lowest_confidence=min(conf for conf, _ in seen), visits=len(seen),
                             new="no_category" if missing or weak else old))
        r = pd.DataFrame(rows)

        def table(col):
            return {k: {"total": len(g), **{n: int((g[col] == n).sum()) for n in OUTCOMES}} for k, g in
                    [(k, r[r.truth == k]) for k in TRUTHS] + [("all lesions", r)]}

        only = r[(r.new == "no_category") & (r.old != "no_category")]
        return {"model_only": table("model_only"), "old_checks": table("old"), "all_checks": table("new"),
                "lesions_with_weak_outline": int(r.weak_outline.sum()), "lesions_with_missing_outline": int(r.missing_outline.sum()),
                "referred_only_by_outline_checks": [dict(image_id=x.image_id, truth=x.truth, before=x.old, reason="missing outline" if x.missing_outline
                                                         else "outline confidence below 0.85", lowest_confidence=round(x.lowest_confidence, 4)) for x in only.itertuples()],
                "not_scored": [dict(image_id=o["image_id"], reason="fewer than two visits with an outline: the website refers it") for o in dropped]}


def single_rule_v1(run):
    """The single-visit rule of evaluate_paper.py on the v0.1.0 validation lesions, plus the second cut-off."""
    from choose import single_visit
    return single_visit(run)


def reproduce_v1(s, cov, safety):
    """Differences from results/paper_2026-12-13/results.json."""
    old, diffs = load_json(V1_RESULTS), []

    def same(name, was, now):
        if abs(was - now) > 1e-6:
            diffs.append(f"{name}: was {was!r}, now {now!r}")

    for k in NAMES:
        same(f"sequence {k}", old["a_sequence_model"][k]["value"], s["sequence"][k])
        same(f"single visit {k}", old["b_single_visit_model"][k]["value"], s["single_main"][k])
    same("growth rule AUROC", old["c_growth_rule"]["auroc"]["value"], s["growth"]["auroc"])
    same("coverage", old["d_conformal"]["coverage"]["value"], cov["per_lesion"]["coverage"])
    same("CI low", old["e_bootstrap_ci"]["low"]["value"], s["sequence"]["ci"][0])
    same("CI high", old["e_bootstrap_ci"]["high"]["value"], s["sequence"]["ci"][1])
    key = dict(zip(("melanoma_changing", "melanoma_no_visible_change", "benign_suspicious_change", "benign_no_suspicious_change", "all_lesions"),
                   (*TRUTHS, "all lesions")))
    for how, mine in (("all_checks", "old_checks"), ("model_only", "model_only")):
        for a, b in key.items():
            for n in ("total", *OUTCOMES):
                same(f"safety {how} {a} {n}", old["f_safety"][how][a][n], safety[mine][b][n])
    return diffs


def environment():
    v = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions()}
    return {"venv": Path(sys.prefix).as_posix(), "python": sys.version.split()[0], "os": platform.platform(), "libraries": dict(sorted(v.items()))}


# ------------------------------------------------------------------ text
def f3(v):
    return f"{v:.3f}"


def markdown(d):
    a, b, g, f = d["item1_v1"], d["item1_v2"], d["grouping"], d["frozen"]
    out = ["# MelanoTrack paper results, version 2", "", d["what"], "",
           f"- Choices frozen in commit `{d['freeze_commit']}`; test run {d['created']}",
           f"- v0.1.0 numbers reproduced first: {d['v1_reproduced']['values_compared']} compared, {len(d['v1_reproduced']['differences'])} differences",
           "- \"New\" = model retrained on the grouped split. Full-precision values are in `results.json`.", ""]

    def rows(pick, names=NAMES):
        return [f"| {LABEL[k]} | {f3(pick(a)[k])} | {f3(pick(b)[k])} | {pick(b)[k] - pick(a)[k]:+.3f} |" for k in names]

    def ci(v):
        return f"{f3(v[0])} to {f3(v[1])}"

    c1, c2 = g["v1_split_crossing"]["pictures_and_recod_only"], g["v1_split_crossing"]["with_lesion_and_patient_ids"]
    out += ["## Item 1. Grouped split", "",
            f"- {g['groups_with_ids']['images']} images form {g['groups_with_ids']['groups']} groups ({g['groups_with_ids']['groups_of_2_or_more']} with two or more images). "
            f"Without the archive ids (picture matches and the earlier groups only): {g['groups_by_picture_and_recod']['groups']} groups.",
            f"- The known pair of test images is in one group: {'yes' if g['known_pair']['known_pair_in_one_group'] else 'NO'}.",
            f"- v0.1.0 split: {c2['groups']} groups spanned partitions ({c2['images']} images); {c2['groups_with_test']} of them included test images ({c2['test_images']} test images). "
            f"Without the archive ids: {c1['groups']} groups, {c1['groups_with_test']} with test images.",
            f"- Grouped split: {g['v2_split_crossing']['groups']} groups span partitions. Sizes: " + ", ".join(f"{k} {v}" for k, v in g["sizes_v2"].items()) + ".",
            f"- Split file `{g['split_file']}`, SHA-256 `{g['split_sha256']}`.", "",
            f"### Sequence model ({b['n']} test lesions, {b['progressed']} progressed)", "", "| Metric | v0.1.0 | New | Difference |", "|---|---|---|---|",
            *rows(lambda x: x["sequence"]), f"| AUROC 95% CI | {ci(a['sequence']['ci'])} | {ci(b['sequence']['ci'])} | |",
            f"| Conformal coverage (marginal, per lesion) | {f3(d['item2']['v1']['test_marginal']['per_lesion']['coverage'])} | {f3(d['item2']['v2']['test_marginal']['per_lesion']['coverage'])} | "
            f"{d['item2']['v2']['test_marginal']['per_lesion']['coverage'] - d['item2']['v1']['test_marginal']['per_lesion']['coverage']:+.3f} |",
            f"| Growth rule AUROC | {f3(a['growth']['auroc'])} | {f3(b['growth']['auroc'])} | {b['growth']['auroc'] - a['growth']['auroc']:+.3f} |", "",
            "### Single-visit model, main cut-off", "", "| Metric | v0.1.0 | New | Difference |", "|---|---|---|---|", *rows(lambda x: x["single_main"]),
            f"| AUROC 95% CI | {ci(a['single_main']['ci'])} | {ci(b['single_main']['ci'])} | |", "",
            "### Test lesions the image models never saw", "", f"The U-Net and the classifier could not be retrained here. {d['image_models_saw']} test lesions share a lesion or patient with their "
            f"training or model-selection images. Without them ({d['clean_v2']['n']} lesions left):", "",
            "| AUROC | v0.1.0 | New |", "|---|---|---|", *[f"| {t} | {f3(d['clean_v1'][k]['auroc'])} | {f3(d['clean_v2'][k]['auroc'])} |" for k, t in
                                                             (("sequence", "Sequence model"), ("single_main", "Single visit"), ("growth", "Growth rule"))], "",
            f"**Conclusion:** {d['conclusion']}", ""]

    i2 = d["item2"]
    out += ["## Item 2. Conformal coverage (target 0.90, tolerance 0.02)", "",
            f"The calibration split ({f['conformal']['calibration_lesions']} lesions) already existed and is used for nothing else but the disagreement limit. "
            f"Variant chosen on calibration data: **{f['conformal']['chosen']}**.", "",
            "| Test coverage | v0.1.0 | New, marginal | New, class-conditional |", "|---|---|---|---|"]
    three = [i2["v1"]["test_marginal"], i2["v2"]["test_marginal"], i2["v2"]["test_class_conditional"]]
    out += [f"| {t} | " + " | ".join(f3(x[k]["coverage"]) for x in three) + " |" for k, t in (("per_lesion", f"Per lesion ({b['n']})"), ("per_visit", f"Per visit ({three[1]['per_visit']['n']})"))]
    out += [f"| Lesions with exactly one outcome | " + " | ".join(f3(x["per_lesion"]["one_outcome"]) for x in three) + " |", "", i2["verdict"], "",
            "### Where it misses (v0.1.0 quantile)", "", "The quantile was fitted on the calibration lesions, so their overall coverage is about 0.90 by construction.", "", "| | Calibration | Test |", "|---|---|---|"]
    cal, te = i2["v1"]["calibration_marginal"], i2["v1"]["test_marginal"]

    def cell(x, k, s):
        v = x[k].get(s)
        return f"{f3(v['coverage'])} (n={v['n']})" if v else "-"

    out += [f"| Overall, per lesion | {f3(cal['per_lesion']['coverage'])} (n={cal['per_lesion']['n']}) | {f3(te['per_lesion']['coverage'])} (n={te['per_lesion']['n']}) |"]
    out += [f"| {t}, per lesion | {cell(cal, k, s)} | {cell(te, k, s)} |" for k, s, t in (
        ("per_lesion_by_class", "0", "Not progressed"), ("per_lesion_by_class", "1", "Progressed"), *[("per_lesion_by_truth", x, x.capitalize()) for x in TRUTHS],
        *[("per_lesion_by_source", x, x.replace("isic", "ISIC ")) for x in ("isic2017", "isic2019", "isic2020")])]
    out += [f"| After visit {n}, per visit | {cell(cal, 'per_visit_by_visit_number', n)} | {cell(te, 'per_visit_by_visit_number', n)} |" for n in "2345"]

    def safety(title, s):
        t = ["", f"### {title}", "", "| Lesions | Total | Specialist | Shortened interval | Routine | No category |", "|---|---|---|---|---|---|"]
        for k in (*TRUTHS[:2], "all lesions"):
            o, n = s["old_checks"][k], s["all_checks"][k]
            t.append(f"| {k.capitalize()} | {n['total']} | " + " | ".join(f"{o[c]} → {n[c]}" for c in OUTCOMES) + " |")
        o, n = s["old_checks"]["all lesions"], s["all_checks"]["all lesions"]
        return [*t, "", f"Lesions without a category: {100 * o['no_category'] / o['total']:.1f} % → {100 * n['no_category'] / n['total']:.1f} %. "
                        f"Weak outline in {s['lesions_with_weak_outline']} lesions, missing outline in {s['lesions_with_missing_outline']}."]

    s1, s2 = d["item3"]["v1"], d["item3"]["v2"]
    out += ["", "## Item 3. Safety counts with every website check", "", "Old checks → all checks (outline confidence below 0.85 and missing outlines added).",
            *safety("v0.1.0 model", s1), *safety(f"New model ({f['conformal']['chosen']} conformal sets)", s2)]
    for title, s in (("v0.1.0", s1), ("new model", s2)):
        out += ["", f"### Referred only because of the outline, {title} ({len(s['referred_only_by_outline_checks'])})", "", "| Image | True state | Before | Reason | Lowest confidence |", "|---|---|---|---|---|",
                *[f"| {x['image_id']} | {x['truth']} | {x['before']} | {x['reason']} | {x['lowest_confidence']:.3f} |" for x in s["referred_only_by_outline_checks"]]]
        out += ["", *[f"Not scored: {x['image_id']} ({x['reason']})." for x in s["not_scored"]]]

    out += ["", "## Item 4. Single-visit cut-offs, frozen before the test run", "",
            "Main: the rule of t2 (95 % of validation lesions that did not progress stay below it). Second: the rule of t1 (95 % of validation lesions that progressed reach it). "
            "Rules: `training/sequence/paper_v2/choose.py`, `single_visit()`.", "", "| Metric | v0.1.0 main | New main | v0.1.0 second | New second |", "|---|---|---|---|---|",
            *[f"| {LABEL[k]} | " + " | ".join(f3(x[w][k]) for w in ("single_main", "single_second") for x in (a, b)) + " |" for k in NAMES],
            "| Cut-off | " + " | ".join(f"{x[w]['cutoff']:.4f}" for w in ("single_main", "single_second") for x in (a, b)) + " |", "",
            "## Environment", "", f"`{d['environment']['venv']}`, Python {d['environment']['python']}, {d['environment']['os']}, "
            + ", ".join(f"{k} {d['environment']['libraries'].get(k, 'not installed')}" for k in ("numpy", "scipy", "scikit-learn", "scikit-image", "shap", "pandas", "torch", "onnxruntime", "opencv-python-headless")) + ".", "",
            "## Limitations and things not done", "", *[f"- {x}" for x in d["limitations"]], ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearse", action="store_true", help="run on the calibration lesions instead of the test lesions")
    args = ap.parse_args()
    f = load_json(FROZEN)
    if not args.rehearse:
        check_frozen()
    check_files(f)
    split, where = ("cal", DATA / "rehearsal") if args.rehearse else ("test", OUT)
    outline = outline_table(split)
    tau_ood = load_json(MODEL_DIR / "classifier.json")["ood"]["tau_ood"]
    chosen = f["conformal"]["quantiles"][f["conformal"]["chosen"]]
    v1_visits = WORK / "visits.npz"
    q1 = load_json(MODEL_DIR / "sequence.json")["conformal"]["q_hat"]
    q1 = {"stable": q1, "progressed": q1}
    one = System("v1", MODEL_DIR, v1_visits, split, q1, single_rule_v1(Runner(MODEL_DIR, v1_visits)), tau_ood)
    two = System("v2", MODEL_V2, DATA / "visits_grouped.npz", split, chosen, f["single_visit"], tau_ood)
    missing = [s["image_id"] for x in (one, two) for s in x.samples if (s["image_id"], "prog", 0) not in outline]
    if missing and args.rehearse:  # the rehearsal only tests the code: stand-in values where none are computed yet
        outline.update({(i, v, t): (0.95, 5000) for i in set(missing) for v in ("prog", "calm") for t in range(5)})
    elif missing:
        raise SystemExit(f"STOPPED: no outline confidence for {len(set(missing))} lesions")

    s1, s2 = one.scores(), two.scores()
    cov = {"v1": {"test_marginal": one.coverage(q1)}, "v2": {f"test_{k}": two.coverage(q) for k, q in f["conformal"]["quantiles"].items()}}
    cal1 = System("v1 cal", MODEL_DIR, v1_visits, "cal", q1, one.single_rule, tau_ood)
    cal2 = System("v2 cal", MODEL_V2, DATA / "visits_grouped.npz", "cal", chosen, f["single_visit"], tau_ood)
    cov["v1"]["calibration_marginal"] = cal1.coverage(q1)
    cov["v2"].update({f"calibration_{k}": cal2.coverage(q) for k, q in f["conformal"]["quantiles"].items()})
    safe1, safe2 = one.safety(outline), two.safety(outline)
    diffs = [] if args.rehearse else reproduce_v1(s1, cov["v1"]["test_marginal"], safe1)
    if not args.rehearse and (one.ids != two.ids or not np.array_equal(one.y, two.y)):
        diffs.append("the two versions are not scored on the same lesions and follow-ups")
    if diffs:
        raise SystemExit("STOPPED: v0.1.0 does not reproduce:\n" + "\n".join(diffs))

    table = pd.read_csv(SPLIT_CSV).set_index("image_id")
    saw = table.image_models_saw_group.to_dict()
    clean1, clean2 = (np.array([not saw[i] for i in x.ids]) for x in (one, two))

    def conclusions(s, c, safe):
        return [s["difference_ci"]["sequence_minus_single"][0] > 0, s["difference_ci"]["sequence_minus_growth"][0] > 0,
                c["per_lesion"]["coverage"] < TARGET - TOLERANCE, safe["all_checks"][TRUTHS[0]]["routine_monitoring"] == 0]

    was, now = conclusions(s1, cov["v1"]["test_marginal"], safe1), conclusions(s2, cov["v2"]["test_marginal"], safe2)
    changed = [t for t, x, y in zip(f["conclusions_checked"], was, now) if x != y]
    text = ("The grouped split does not change any of the four conclusions checked." if not changed
            else "The grouped split changes this: " + "; ".join(f"'{t}' was {'true' if was[f['conclusions_checked'].index(t)] else 'false'} and no longer is" for t in changed) + ".")
    final = cov["v2"][f"test_{f['conformal']['chosen']}"]
    verdict = " ".join(f"{t}: {v:.3f}, {'within' if abs(v - TARGET) <= TOLERANCE + 1e-12 else 'above' if v > TARGET else '**missed**: below'} the 0.88-0.92 band."
                       for t, v in (("Chosen variant per lesion", final["per_lesion"]["coverage"]), ("Per visit", final["per_visit"]["coverage"])))
    d = {"what": "Sequence model on SIMULATED follow-up of public ISIC images. Not clinical performance, and not the Week 14 gradient-boosted model.",
         "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "run_commit": git("rev-parse", "HEAD"),
         "freeze_commit": git("log", "-1", "--format=%H", "--", FROZEN.relative_to(REPO).as_posix()) or "not committed", "frozen": f,
         "v1_reproduced": {"values_compared": 0 if args.rehearse else 70, "differences": diffs}, "grouping": load_json(OUT / "grouping.json"),
         "item1_v1": s1, "item1_v2": s2, "auroc_v2_minus_v1_ci": list(T.boot(two.y, two.p, one.p)[1]) if one.ids == two.ids else None,
         "image_models_saw": int((~clean2).sum()), "clean_v1": one.scores(clean1), "clean_v2": two.scores(clean2),
         "conclusions": {"checked": f["conclusions_checked"], "v1": was, "v2": now}, "conclusion": text,
         "item2": {**cov, "verdict": verdict}, "item3": {"v1": safe1, "v2": safe2},
         "environment": environment(),
         "limitations": [
             "The follow-up visits are simulated; only the latest photo of each lesion is real.",
             "The v0.1.0 results on these test lesions were known before this work started. The v2 choices did not use them, but the test set is not untouched.",
             "The single-visit IMAGE model (EfficientNet-B3) and the U-Net were not retrained: that needs the Colab GPU and the full image sets. Only the calibration and cut-offs of the single-visit score were redone. "
             "The growth rule has nothing to train.",
             "ISIC lesion and patient ids exist for only part of the ISIC 2017 images, and picture matching finds the same lesion only when details agree, so some overlap may remain.",
             "The ISIC 2019/2020 images the classifier trained on were compared with the test set through archive ids only, not by picture.",
             "Outline confidence uses the website's 8 views; the stored outlines and measurements of the simulated visits use 1 view, as in v0.1.0.",
             "Per-visit coverage counts several visits of one lesion, which are not independent; conformal guarantees hold per lesion only.",
             "The website itself still runs v0.1.0 with marginal sets; nothing in the website was changed."]}
    where.mkdir(parents=True, exist_ok=True)
    save_json(where / "results.json", d)
    (where / "results.md").write_text(markdown(d), encoding="utf-8", newline="\n")
    print("written", where.relative_to(REPO).as_posix(), "|", text, "|", verdict)


if __name__ == "__main__":
    main()
