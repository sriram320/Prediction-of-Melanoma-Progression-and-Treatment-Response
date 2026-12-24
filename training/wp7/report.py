"""False-alarm tables from training/data/wp7/scores.csv: totals and groups only, nothing per lesion.

    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\report.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WORK, OUT = REPO / "training" / "data" / "wp7", REPO / "results" / "wp7_uq_2026-12-24"
NAMES = {"v2": "v2", "v3": "v3", "wp4b": "wp4b warning"}


def ci(top, bottom, pat):
    """Share with a 95 % interval from 2,000 resamples of patients (seed 0)."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    ids = np.unique(pat)
    a, b = (np.array([v[pat == p].sum() for p in ids]) for v in (top, bottom))
    if not b.sum():
        return dict(n=0, of=0, share=None, ci=None)
    i = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    with np.errstate(invalid="ignore"):
        q = np.nanquantile(a[i].sum(1) / b[i].sum(1), [0.025, 0.975])
    return dict(n=int(top.sum()), of=int(bottom.sum()), share=float(top.sum() / bottom.sum()), ci=[float(x) for x in q])


def main():
    t = pd.read_csv(WORK / "scores.csv").fillna({"v2_reasons": "", "v3_reasons": ""})
    dx = pd.read_csv(WORK / "photos.csv").drop_duplicates("lesion").set_index("lesion").diagnosis
    t["tissue"] = t.lesion_id.map(dx) != "benign"
    alarm, silent = {}, {}
    for m in ("v2", "v3"):
        alarm[m], silent[m] = t[f"{m}_outcome"].isin(["shortened", "specialist"]), t[f"{m}_outcome"] == "no category"
    alarm["wp4b"], silent["wp4b"] = t.wp4b_warned.astype(bool), ~t.wp4b_judged.astype(bool)
    every = pd.Series(True, index=t.index)
    groups = {"All lesions": every, "2 visits": t.visits == 2, "3 visits": t.visits == 3, "4 or more visits": t.visits >= 4,
              "General-population patients": t.patient_id.str.startswith("General"), "High-risk patients": t.patient_id.str.startswith("HighRisk"),
              "Judged benign by eye": ~t.tissue, "Tissue-tested, not cancer": t.tissue}
    res = dict(lesions=len(t), patients=int(t.patient_id.nunique()), models={})
    pat = t.patient_id.to_numpy()
    for m in NAMES:
        r = dict(groups={})
        for g, use in groups.items():
            u = use.to_numpy()
            r["groups"][g] = dict(false_alarm=ci(alarm[m][u], every[u], pat[u]), false_alarm_of_answered=ci((alarm[m] & ~silent[m])[u], (~silent[m])[u], pat[u]), no_answer=ci(silent[m][u], every[u], pat[u]))
        p = t.assign(a=alarm[m]).groupby("patient_id").a.any()
        r["patients_with_a_false_alarm"] = [int(p.sum()), len(p)]
        if m != "wp4b":
            r["outcomes"] = t[f"{m}_outcome"].value_counts().to_dict()
            r["reasons_for_no_answer"] = t.loc[silent[m], f"{m}_reasons"].str.split(";").explode().value_counts().to_dict()
        res["models"][m] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda d: "-" if d["share"] is None else f"{d['share']:.1%} ({d['n']}/{d['of']:,}; {d['ci'][0]:.1%} to {d['ci'][1]:.1%})"  # noqa: E731
    L = ["# WP7 results: false alarms on new UQ patients", "", "Protocol: `training/wp7/PROTOCOL.md`, committed before scoring. Frozen models and cut-offs; scored once; nothing changed afterwards.", "",
         f"**{len(t):,} lesions of {res['patients']} patients, none diagnosed as cancer.** This measures false alarms only. It says nothing about finding melanomas.", "",
         "| Model | False alarms, all lesions | False alarms, lesions with an answer | No answer | Patients with a false alarm |", "|---|---|---|---|---|"]
    for m, n in NAMES.items():
        r = res["models"][m]
        a = r["groups"]["All lesions"]
        L.append(f"| {n} | {f(a['false_alarm'])} | {f(a['false_alarm_of_answered'])} | {f(a['no_answer'])} | {r['patients_with_a_false_alarm'][0]} of {r['patients_with_a_false_alarm'][1]} |")
    L += ["", "False alarm: v2 and v3 give shortened interval or specialist referral; the wp4b warning fires. No answer: v2 and v3 give no category, which the website sends to a dermatologist; "
          "for wp4b, the photos do not line up. Intervals: 95 %, patients resampled 2,000 times."]
    for m, n in NAMES.items():
        r = res["models"][m]
        L += ["", f"## {n}", "", "| Lesions | False alarms | No answer |", "|---|---|---|", *[f"| {g} | {f(v['false_alarm'])} | {f(v['no_answer'])} |" for g, v in r["groups"].items()]]
        if "outcomes" in r:
            L += ["", "Outcomes: " + ", ".join(f"{k} {v:,}" for k, v in r["outcomes"].items()) + ".", "", "Reasons for no answer (a lesion can have several): " + ", ".join(f"{k} {v:,}" for k, v in r["reasons_for_no_answer"].items()) + "."]
    L += ["", "## Limits", "", "- **Time between visits is the published plan (every six months), not real dates.** Real dates are not released.",
          "- New patients, but not a new clinic: v3 was trained on other patients' lesions from the same university.",
          "- Most lesions were called benign by eye and follow-up, not by a tissue test.", "- Tests of false alarms only: no cancer is in this set.", "",
          "Data: Ghahari et al., UQ eSpace, doi 10.48610/a13deaf; Ghahari et al., Sci Data 12, 1602 (2025), doi 10.1038/s41597-025-05880-2.", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
