"""Writes results/v3_2026-12-23/results.md from results.json (no computation beyond formatting).

  D:\\ml-venv\\Scripts\\python.exe training/v3/write_results_md.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "v3_2026-12-23"
OUTCOMES = ["specialist", "shortened", "routine", "no category"]


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def ci(v):
    return f"{v[0]:.3f}–{v[1]:.3f}"


def table(rows: dict) -> list[str]:
    out = ["| | Specialist | Shortened | Routine | No category |", "|---|---|---|---|---|"]
    for lab, d in rows.items():
        out.append(f"| {lab.capitalize()} ({sum(d.values()):,}) | " + " | ".join(f"{d[o]:,}" for o in OUTCOMES) + " |")
    return out


def main():
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    t = r["test_set"]
    L = ["# Model v3: test results (real ISIC follow-up, scored once on 23 Dec 2026)", "",
         f"Model: {r['model']}. Methods: `methods.md`. Per-lesion scores: `test_scores.csv`. Intervals: {r['bootstrap']}.", "",
         "## Test set", "",
         f"- {t['lesions']:,} lesions from {t['patients']} patients; {t['melanomas']} melanomas (16 patients), all among Vyshnavi's "
         f"634 held-out lesions and **scored before** by her model and by v2.",
         f"- {t['new_lesions']:,} lesions never scored before, **all benign** ({t['new_lesions_melanomas']} melanomas): they add to "
         "specificity only.",
         f"- {t['scored']:,} lesions scored ({t['scored_melanomas']} melanomas); {t['not_scored_referred']} have fewer than two visits "
         "with a lesion found and are referred.", "",
         "## Ranking (every scored lesion, checks off)", "",
         "| Score | AUROC (95 % CI) | AUPRC (95 % CI) |", "|---|---|---|"]
    for k, m in r["ranking"].items():
        L.append(f"| {k} | {m['auroc']:.3f} ({ci(m['auroc_ci'])}) | {m['auprc']:.3f} ({ci(m['auprc_ci'])}) |")
    L.append(f"\nPrevalence {r['ranking']['v3 (stage 2)']['prevalence']:.3f} ({t['scored_melanomas']} of {t['scored']:,}).\n")
    m = r["v3_minus_single_image"]
    L += ["**Main comparison, v3 minus the single image (paired):** "
          f"{m['difference']:+.3f} ({m['ci'][0]:+.3f} to {m['ci'][1]:+.3f}). **{m['statement']}**", ""]
    for k, name in (("v3_minus_change_only", "change only"), ("v3_minus_stage1", "stage 1 alone")):
        m = r[k]
        L.append(f"- v3 minus {name}: {m['difference']:+.3f} ({m['ci'][0]:+.3f} to {m['ci'][1]:+.3f}).")
    v = r.get("vyshnavi_model_same_lesions")
    if v:
        L += ["", f"**Vyshnavi's model on her {v['lesions']} lesions in test ({v['melanomas']} melanomas):** hers "
              f"{v['vyshnavi']['auroc']:.3f} ({ci(v['vyshnavi']['auroc_ci'])}), v3 {v['v3']['auroc']:.3f} ({ci(v['v3']['auroc_ci'])}); "
              f"difference {v['v3_minus_vyshnavi']['difference']:+.3f} ({v['v3_minus_vyshnavi']['ci'][0]:+.3f} to "
              f"{v['v3_minus_vyshnavi']['ci'][1]:+.3f})."]
    if "v2" in r:
        s = r["v2"]["same_lesions"]
        L += ["", f"**v2 on the same lesions ({s['v2']['lesions']:,} with a v2 risk, {s['v2']['melanomas']} melanomas):** v2 "
              f"{s['v2']['auroc']:.3f} ({ci(s['v2']['auroc_ci'])}), v3 {s['v3']['auroc']:.3f} ({ci(s['v3']['auroc_ci'])}); difference "
              f"{s['v3_minus_v2']['difference']:+.3f} ({s['v3_minus_v2']['ci'][0]:+.3f} to {s['v3_minus_v2']['ci'][1]:+.3f})."]
    o = r["outcomes_all_checks"]
    L += ["", "## Categories with every check on (all test lesions)", ""] + table(o["all_lesions"])
    L += ["", f"- **{o['melanomas_given_category']} of {t['melanomas']} melanomas get a category; "
          f"{o['all_lesions']['melanoma']['routine']} are marked routine monitoring.** The others are referred.",
          f"- Share of lesions given a category: {o['share_given_category']:.1%}."]
    c = r["at_cutoffs_lesions_given_a_category"]
    for k in ("t1", "t2"):
        x = c[k]
        L.append(f"- At {k} = {x['cutoff']:.5f}, among lesions given a category: sensitivity {f3(x['sensitivity'])} "
                 f"({x['melanomas_at_or_above']} of {x['melanomas']}), specificity {f3(x['specificity'])} ({x['benign_below']:,} of {x['benign']:,}).")
    if "v2" in r:
        L += ["", "**v2, every check on, same lesions:**", ""] + table(r["v2"]["outcomes_all_checks"])
        L.append(f"\nShare given a category: {r['v2']['share_given_category']:.1%}.")
    L += ["", "## Referral reasons (a lesion can have several)", "", "| Reason | Lesions | Melanomas | Only reason |", "|---|---|---|---|"]
    for k, x in sorted(r["reasons"].items(), key=lambda kv: -kv[1]["lesions"]):
        L.append(f"| {k} | {x['lesions']:,} | {x['melanomas']} | {x['only_reason']:,} |")
    dz = r["disagreement"]
    L += ["", f"**Disagreement check** ({dz['measure_used']} measure, amendment of 23 Dec 2026), on the {dz['reaching_check']:,} lesions "
          f"reaching it ({dz['melanomas_reaching']} melanomas): stopped {dz['used_measure']['stopped']} ({dz['used_measure']['melanomas']} "
          f"melanomas). **The original measure would have stopped {dz['original_measure_would_stop']['stopped']} "
          f"({dz['original_measure_would_stop']['melanomas']} melanomas).**", ""]
    off = r["outcomes_checks_off"]
    L += ["## Checks off (every scored lesion)", ""] + table(off["scored_lesions"])
    for k in ("t1", "t2"):
        x = off[k]
        L.append(f"\n- At {k}: sensitivity {f3(x['sensitivity'])} ({x['melanomas_at_or_above']} of {x['melanomas']}), specificity "
                 f"{f3(x['specificity'])} ({x['benign_below']:,} of {x['benign']:,}).")
    cc = r["conformal_coverage"]
    L += ["", f"## Conformal coverage (target {cc['target']:.2f}; {cc['lesions']:,} lesions reaching the conformal step)", "",
          f"- Marginal {cc['marginal']:.3f}; " + "; ".join(f"{k} {x['coverage']:.3f} (n {x['n']:,})" for k, x in cc["per_outcome"].items()) + ".",
          "- By visits: " + "; ".join(f"{k}: {x['coverage']:.3f} (n {x['n']})" for k, x in cc["by_visits"].items()) + ".",
          f"- Sets with a single outcome: {cc['single_outcome_share']:.1%}.", "", "## Subgroups", ""]
    for name, x in r["subgroups"].items():
        L += [f"**{name}:** {x['lesions']:,} lesions, {x['melanomas']} melanomas; given a category {x['share_given_category']:.1%}; "
              f"benign below t1 among those given a category {f3(x['specificity_t1_given_category'])}, checks off {f3(x['specificity_t1_checks_off'])}."]
        if "ranking_v3" in x:
            L[-1] += f" v3 AUROC {x['ranking_v3']['auroc']:.3f} ({ci(x['ranking_v3']['auroc_ci'])})."
        L += [""] + table(x["outcomes"]) + [""]
    L += ["**By source:**", "", "| Source | Lesions | Melanomas | Specialist | Shortened | Routine | No category |", "|---|---|---|---|---|---|---|"]
    for k, x in r["by_source"].items():
        L.append(f"| {k} | {x['lesions']:,} | {x['melanomas']} | " + " | ".join(f"{x[o]:,}" for o in OUTCOMES) + " |")
    if "v2_reproduction_vyshnavi" in r:
        q = r["v2_reproduction_vyshnavi"]
        L += ["", f"**v2 reproduction:** on {q['lesions']} of Vyshnavi's lesions, the same risk for {q['same_risk']}, the same category for "
              f"{q['same_category']} and the same reasons for {q['same_reasons']} (risk compared at 4 decimals). The rerun, not her stored rows, "
              "is used for every v2 figure above. The cause of the differences was not found: see the methods note"
              + (f". First {len(q['differing'])} differing lesions: {', '.join(q['differing'])}." if q["differing"] else ".")]
    L += ["", "## Limits", "",
          "- 20 test melanomas from 16 patients, all scored before by Vyshnavi's model and by v2: every interval is wide.",
          "- The 1,420 new test lesions are all benign; a cleaner test set needs new data (for example the UQ dataset).",
          "- The image classifier trained on images of the training patients (pool C); rule R2 keeps its probability out of stage 1.",
          "- The disagreement measure was amended after calibration labels were seen, before any test lesion was read.", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
