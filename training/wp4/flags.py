"""WP4 (training/wp4/PROTOCOL.md): refit the six change flags on pool C benign lesions, check on calibration."""
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "v3"))
sys.path.insert(0, str(REPO / "vyshnavi"))
from common import SPLIT_FILE, WORK, Log  # noqa: E402
from melanotrack_addons.change_flags import FLAGS, change_vector, fit_thresholds  # noqa: E402

OUT = REPO / "results" / "wp4_2026-12-24"
DAYS_PER_MONTH, N_BOOT = 30.44, 2000


def pairs(split: str) -> pd.DataFrame:
    sp = pd.read_csv(SPLIT_FILE)
    sp = sp[sp.split == split]
    rows = []
    for lid, pid, lab in zip(sp.lesion_id, sp.patient_id, sp.label):
        rec = pickle.loads((WORK / "parts" / f"{lid}.pkl").read_bytes())
        vis = [(k, v) for k, v in enumerate(rec.get("visits") or []) if v.get("found") and v.get("feats")]
        if len(vis) < 2:
            continue
        (kb, b), (kl, l) = vis[0], vis[-1]
        base = dict(b["feats"], eq_diameter=float(np.sqrt(b["area_frac"])))
        latest = dict(l["feats"], eq_diameter=float(np.sqrt(l["area_frac"])))
        months = (l["day"] - b["day"]) / DAYS_PER_MONTH
        cb = l.get("change_base") or {}
        aligned = bool(kb == 0 and cb.get("align_ok") == 1)
        rows.append(dict(lesion_id=lid, patient_id=str(pid), label=int(lab), months=months, aligned=aligned,
                         **change_vector(base, latest, months)))
    return pd.DataFrame(rows)


def auroc(y, s):
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if not n1 or not n0:
        return np.nan
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rate_ci(fired: np.ndarray, groups: np.ndarray, boots) -> dict:
    if not len(fired):
        return dict(n=0, rate=None, ci=None)
    bs = [fired[i].mean() for i in boots]
    return dict(n=int(len(fired)), fired=int(fired.sum()), rate=float(fired.mean()),
                ci=[float(v) for v in np.quantile(bs, [0.025, 0.975])])


def boot(groups, seed=0):
    pats = np.unique(groups)
    rows = {p: np.flatnonzero(groups == p) for p in pats}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[p] for p in rng.choice(pats, len(pats))]) for _ in range(N_BOOT)]


def main():
    log = Log("wp4_flags")
    log.header("WP4: CHANGE FLAGS (fit: pool C benign; check: calibration; no test lesion is read)")
    OUT.mkdir(parents=True, exist_ok=True)
    tr, cal = pairs("train"), pairs("calibration")
    log(f"pairs: pool C {len(tr):,} ({int(tr.label.sum())} melanomas), calibration {len(cal):,} ({int(cal.label.sum())} melanomas)")
    fit = tr[tr.label == 0]
    thr = fit_thresholds(fit.to_dict("records"), 0.95)
    log("thresholds: " + ", ".join(f"{k} {v:.4g}" for k, v in thr.items()))
    res = dict(protocol="training/wp4/PROTOCOL.md", fitted_on=dict(benign_pairs=int(len(fit)), patients=int(fit.patient_id.nunique())),
               thresholds=thr, check={}, in_sample_benign_rate={})
    for k in thr:
        res["in_sample_benign_rate"][k] = float((fit[k] > thr[k]).mean())
    for subset, d in (("all_pairs", cal), ("aligned_pairs", cal[cal.aligned])):
        d = d.reset_index(drop=True)
        out = dict(pairs=int(len(d)), melanomas=int(d.label.sum()))
        for lab, name in ((0, "benign"), (1, "melanoma")):
            s = d[d.label == lab].reset_index(drop=True)
            b = boot(s.patient_id.to_numpy()) if len(s) else []
            out[name] = {k: rate_ci((s[k] > thr[k]).to_numpy(), s.patient_id.to_numpy(), b) for k in thr}
            anyf = np.zeros(len(s), bool)
            for k in thr:
                anyf |= (s[k] > thr[k]).to_numpy()
            out[name]["any_flag"] = rate_ci(anyf, s.patient_id.to_numpy(), b)
        out["auroc_of_change_value"] = {k: auroc(d.label.to_numpy(), d[k].fillna(-np.inf).to_numpy()) for k in FLAGS}
        res["check"][subset] = out
        log(f"calibration, {subset}: {len(d):,} pairs; any flag: benign {out['benign']['any_flag']['rate']:.3f}, "
            f"melanoma {out['melanoma']['any_flag']['rate'] if out['melanoma']['any_flag']['rate'] is not None else float('nan'):.3f}")
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "change_flags.json").write_text(json.dumps(dict(
        thresholds=thr, quantile=0.95, source="v3 pool C benign lesions, lesion-centred measurements (training/wp4/PROTOCOL.md)",
        fitted=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        note="Not installed in any model folder. Enlargement = diameter relative to the picture, confounded by zoom."), indent=1), encoding="utf-8")
    pc = lambda r: "n/a" if r["rate"] is None else f"{r['rate']:.1%} ({r['ci'][0]:.1%}-{r['ci'][1]:.1%}; {r['fired']}/{r['n']})"  # noqa: E731
    L = ["# WP4 results: change flags refitted on real, lesion-centred follow-up", "",
         "Protocol: `training/wp4/PROTOCOL.md`. Fitted on pool C benign lesions; checked on calibration lesions. No test lesion read.", "",
         f"Fitted on {len(fit):,} benign pairs ({fit.patient_id.nunique()} patients).", "",
         "| Flag | Threshold | Pool C benign (in sample) |", "|---|---|---|"]
    L += [f"| {k} | {v:.4g} | {res['in_sample_benign_rate'][k]:.1%} |" for k, v in thr.items()]
    for subset, out in res["check"].items():
        L += ["", f"## Calibration, {subset.replace('_', ' ')}: {out['pairs']:,} pairs, {out['melanomas']} melanomas", "",
              "| Flag | Benign flagged | Melanoma flagged | AUROC of the change value |", "|---|---|---|---|"]
        for k in list(thr) + ["any_flag"]:
            au = out["auroc_of_change_value"].get(k)
            L.append(f"| {k} | {pc(out['benign'][k])} | {pc(out['melanoma'][k])} | {'' if au is None else f'{au:.3f}'} |")
    L += ["", "Limits: few calibration melanomas, so melanoma rates have wide intervals; enlargement is relative to the",
          "picture and is confounded by zoom; the thresholds are not installed anywhere.", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    log.header("WP4 SUMMARY")
    for line in L[4:]:
        log(line)


if __name__ == "__main__":
    main()
