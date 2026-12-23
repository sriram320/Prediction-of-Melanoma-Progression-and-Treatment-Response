"""WP2 addendum (training/wp2/PROTOCOL_visits.md): v3 stage 1 with and without n_visits / months, pool C only."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402  (helpers, v3 grid and folds; its main() is not run)
from clinical import clinical  # noqa: E402

v3, FEAT34, table, folds, Log, eta = C.v3, C.FEAT34, C.table, C.folds, C.Log, C.eta
OUT = C.REPO / "results" / "wp2_2026-12-23" / "visits_ablation"
SETS = {"a_as_is": FEAT34,
        "b_without_n_visits": [f for f in FEAT34 if f != "n_visits"],
        "c_without_n_visits_months": [f for f in FEAT34 if f not in ("n_visits", "months")]}


def main():
    log = Log("wp2_visits")
    state = dict(line="starting")
    stop = threading.Event()
    threading.Thread(target=lambda: [log(state["line"]) for _ in iter(lambda: stop.wait(10), True)], daemon=True).start()
    OUT.mkdir(parents=True, exist_ok=True)
    log.header("WP2 ADDENDUM: STAGE 1 WITHOUT n_visits / months (pool C only; no calibration or test lesion is read)")
    tr_all = table({"train"}, safety=False)
    tr = tr_all[tr_all.scored].reset_index(drop=True)
    tr = tr.merge(clinical(tr.lesion_id)[["lesion_id", "source"]], on="lesion_id", validate="one_to_one")
    y, g, src = tr.label.to_numpy(int), tr.patient_id.to_numpy(), tr.source.to_numpy()
    fold_of = {r: folds(g, y, v3.K, seed=r) for r in v3.REPEATS}
    boots = C.boot_indices(g)
    msk = src == "MSK"
    boots_msk = C.boot_indices(g[msk])
    n_fits = len(SETS) * sum(len(v) for v in v3.GRID.values()) * len(v3.REPEATS) * v3.K
    done, t0, res, oofs = 0, time.time(), dict(protocol="training/wp2/PROTOCOL_visits.md", sets={}), {}
    for name, feats in SETS.items():
        X = tr[feats].to_numpy(float)
        rows, o_by = [], {}
        for family in v3.ORDER:
            for s in v3.GRID[family]:
                line = f"training: {name} | model {family} | setting {v3.label(s)} | fits {done:,}/{n_fits:,} | time left {eta(done, n_fits, t0)}"
                o = C.cross_val(lambda: v3.make(family, s, seed=0), X, y, fold_of, state, line)
                done += len(v3.REPEATS) * v3.K
                o_by[C.key(family, s)] = o
                aucs = [roc_auc_score(y, r) for r in o]
                rows.append(dict(family=family, setting=json.dumps(s), cv_auroc=float(np.mean(aucs))))
                log(f"training: {name} | model {family} | setting {v3.label(s)} | cross-validation AUROC {np.mean(aucs):.4f}")
        cv = pd.DataFrame(rows)
        cv.to_csv(OUT / f"cv_{name}.csv", index=False)
        family, s, best = C.choose(cv)
        oofs[name] = dict(chosen=o_by[C.key(family, s)], fixed=o_by[C.key(*C.FIXED)])
        d = dict(features=len(feats), chosen=dict(family=family, setting=s))
        for which in ("chosen", "fixed"):
            o = oofs[name][which]
            d[f"{which}_pooled_auroc"] = C.mean_auroc(y, o)
            for s_ in ("MSK", "ViDIR"):
                r = src == s_
                d[f"{which}_auroc_{s_}"] = C.mean_auroc(y[r], o[:, r])
        res["sets"][name] = d
        log(f"{name}: chosen {family} ({v3.label(s)}) pooled {d['chosen_pooled_auroc']:.4f} | MSK {d['chosen_auroc_MSK']:.3f} | "
            f"ViDIR {d['chosen_auroc_ViDIR']:.3f} | fixed v3 setting pooled {d['fixed_pooled_auroc']:.4f}")
        if name == "a_as_is":
            ref = pd.read_csv(C.HERE.parent / "v3" / "cv_stage1.csv")
            m = cv.merge(ref[["family", "setting", "cv_auroc"]], on=["family", "setting"], suffixes=("", "_v3"))
            worst = float((m.cv_auroc - m.cv_auroc_v3).abs().max())
            res["reproduction_of_v3_cv"] = dict(settings=len(m), max_abs_difference=worst)
            log(f"reproduction of v3 cv_stage1.csv: {len(m)} settings, largest difference {worst:.2e}")
    state["line"] = "bootstrap of the paired differences"
    for name in ("b_without_n_visits", "c_without_n_visits_months"):
        for which in ("chosen", "fixed"):
            A, B = oofs[name][which], oofs["a_as_is"][which]
            res["sets"][name][f"{which}_minus_a_pooled"] = C.paired(y, A, B, boots)
            res["sets"][name][f"{which}_minus_a_MSK"] = C.paired(y[msk], A[:, msk], B[:, msk], boots_msk)
    res["counts"] = {s_: dict(lesions=int((src == s_).sum()), melanomas=int(y[src == s_].sum())) for s_ in ("MSK", "UQ", "ViDIR")}
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# Stage 1 without the visit count (pool C cross-validation)", "",
         "Protocol: `training/wp2/PROTOCOL_visits.md`. Intervals: 95 % patient bootstrap. No calibration or test lesion read.", "",
         f"Set (a) reproduces `training/v3/cv_stage1.csv`: largest difference {res['reproduction_of_v3_cv']['max_abs_difference']:.1e}.", "",
         "| Set | Chosen model | Pooled AUROC | MSK | ViDIR | Pooled, v3 setting | MSK, v3 setting |", "|---|---|---|---|---|---|---|"]
    for name, d in res["sets"].items():
        L.append(f"| {name} | {d['chosen']['family']} {d['chosen']['setting']} | {d['chosen_pooled_auroc']:.3f} | {d['chosen_auroc_MSK']:.3f} | "
                 f"{d['chosen_auroc_ViDIR']:.3f} | {d['fixed_pooled_auroc']:.3f} | {d['fixed_auroc_MSK']:.3f} |")
    L += ["", "Paired difference against (a):", "", "| Set | Chosen, pooled | Chosen, MSK | v3 setting, pooled | v3 setting, MSK |", "|---|---|---|---|---|"]
    f = lambda p: f"{p['difference']:+.3f} ({p['ci'][0]:+.3f} to {p['ci'][1]:+.3f})"  # noqa: E731
    for name in ("b_without_n_visits", "c_without_n_visits_months"):
        d = res["sets"][name]
        L.append(f"| {name} | {f(d['chosen_minus_a_pooled'])} | {f(d['chosen_minus_a_MSK'])} | {f(d['fixed_minus_a_pooled'])} | {f(d['fixed_minus_a_MSK'])} |")
    L += ["", f"Counts: " + "; ".join(f"{k} {v['lesions']:,} lesions, {v['melanomas']} melanomas" for k, v in res["counts"].items()) + ".", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    stop.set()
    log.header("WP2 ADDENDUM SUMMARY")
    for line in L[6:]:
        log(line)


if __name__ == "__main__":
    main()
