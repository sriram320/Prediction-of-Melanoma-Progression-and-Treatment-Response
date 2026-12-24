"""WP5 report (training/wp5/PROTOCOL.md) from training/data/wp5/results.jsonl. Development half only.

    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\report.py [--try]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "training" / "data" / "wp5"
OUT = REPO / "results" / "wp5_2026-12-24"
N_BOOT, CATS = 2000, ["routine_monitoring", "shortened_interval", "specialist_referral"]


def boot_ci(values: np.ndarray, units: np.ndarray):
    """95 % interval of a mean, resampling whole units (cluster bootstrap, seed 0)."""
    keys, inv = np.unique(units, return_inverse=True)
    s = np.bincount(inv, values.astype(float), len(keys))
    c = np.bincount(inv, minlength=len(keys)).astype(float)
    pick = np.random.default_rng(0).integers(0, len(keys), (N_BOOT, len(keys)))
    means = s[pick].sum(1) / c[pick].sum(1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def wilson(k: int, n: int, z: float = 1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(mid - half, 0.0)), float(min(mid + half, 1.0))]


def share(mask, units) -> dict:
    mask = np.asarray(mask, bool)
    k, n = int(mask.sum()), int(len(mask))
    ci = wilson(k, n) if k in (0, n) else boot_ci(mask, np.asarray(units))
    return dict(count=k, of=n, share=float(mask.mean()), ci=ci, interval="Wilson" if k in (0, n) else "cluster bootstrap")


def main():
    name = "results_sample.jsonl"
    man = pd.read_csv(WORK / "sample.csv", dtype=str)
    man["key"] = man.set + "|" + man["name"] + "|" + man.case
    lines = [json.loads(x) for x in (WORK / name).read_text(encoding="utf-8").splitlines()]
    img = pd.DataFrame([i for ln in lines for i in ln["images"]]).merge(man, on="key", validate="one_to_one")
    assert set(img.half) == {"dev"}, "a test-half image is in the results"
    assert len(img) == len(man) and not img.key.duplicated().any(), f"sample not complete: {len(img)} of {len(man)}"
    errors = img[img.get("upload_error", pd.Series(index=img.index, dtype=str)).notna()]
    img = img.drop(errors.index).reset_index(drop=True)
    tau = float(np.load(REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v2" / "classifier_ood.npz")["tau_ood"])

    res = dict(protocol="training/wp5/PROTOCOL.md", tau_ood=tau, upload_errors=len(errors),
               images={s: int((img.set == s).sum()) for s in ("scin", "serial", "milk")}, sets={}, distance={})
    for s in ("scin", "serial", "milk"):
        d = img[img.set == s]
        u = d.unit.to_numpy()
        res["sets"][s] = dict(unfamiliar_rejected=share(d.unfamiliar, u), passes_unfamiliar=share(~d.unfamiliar.astype(bool), u),
                              low_quality=share(d.low_quality, u), outline_unsure=share(d.outline, u),
                              passes_every_check=share(d.reasons.map(len) == 0, u))
        q = d.distance.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        res["distance"][s] = {f"p{int(k * 100)}": round(float(v), 2) for k, v in q.items()}
    sc = img[img.set == "scin"]
    for s in ("serial", "milk"):
        both = pd.concat([sc.distance, img[img.set == s].distance])
        r = rankdata(both.to_numpy())
        n1, n0 = len(sc), len(both) - len(sc)
        res["distance"][f"auroc_scin_vs_{s}"] = float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    res["scin_by_shot"] = {str(k): share(~g.unfamiliar.astype(bool), g.unit.to_numpy()) for k, g in sc.groupby("shot")}

    # B: near-copy upper bound, out of every development SCIN image
    b = sc.B if "B" in sc else pd.Series([None] * len(sc), index=sc.index)
    cat = b.map(lambda x: x.get("category") if isinstance(x, dict) else None)
    B = {"images": int(len(sc)), "passed_unfamiliar_and_run": int(b.map(lambda x: isinstance(x, dict)).sum()),
         "any_category": share(cat.notna().to_numpy(), sc.unit.to_numpy()), "by_category": {c: int((cat == c).sum()) for c in CATS}}
    reasons = {}
    for x in b.dropna():
        for r in x.get("reasons") or []:
            reasons[r] = reasons.get(r, 0) + 1
    B["reasons_among_images_run"] = reasons
    res["category_B_near_copy"] = B
    checks = img[img.get("clinical_label_rejected", pd.Series(index=img.index, dtype=object)).notna()]
    res["full_path_check"] = dict(images=int(len(checks)), clinical_label_rejected=int(checks.clinical_label_rejected.astype(bool).sum()))

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pc = lambda x: f"{x['share']:.1%} ({x['ci'][0]:.1%}-{x['ci'][1]:.1%}; {x['count']:,}/{x['of']:,})"  # noqa: E731
    names = dict(scin="SCIN phone photos (should reject)", serial="ISIC serial dermoscopy (should accept)", milk="MILK10k dermoscopy (should accept)")
    L = ["# WP5 results: v2's unfamiliar-image check on images it should and should not accept", "",
         "Protocol: `training/wp5/PROTOCOL.md` with amendment 1. **A seed-0 sample of the development half**, one image per case; "
         "the test half was not read. Images submitted as dermoscopic.",
         f"Threshold tau_ood = {tau:.3f} (unchanged). Intervals: 95 %; cluster bootstrap, or Wilson where the count is 0 or all.", "",
         "| Set | Rejected as unfamiliar | Getting through | Blur/glare | Outline unsure | Passes every image check |",
         "|---|---|---|---|---|---|"]
    for s, v in res["sets"].items():
        L.append(f"| {names[s]} | {pc(v['unfamiliar_rejected'])} | {pc(v['passes_unfamiliar'])} | {pc(v['low_quality'])} | "
                 f"{pc(v['outline_unsure'])} | {pc(v['passes_every_check'])} |")
    L += ["", "## Would a SCIN photo get a category?", "",
          f"- **B, photo plus a near-copy (upper bound):** {pc(B['any_category'])} of sampled SCIN images; "
          f"{B['passed_unfamiliar_and_run']:,} passed the unfamiliar check. By category: "
          + ", ".join(f"{c} {n}" for c, n in B["by_category"].items()) + ".",
          "- Reason codes among the runs: " + json.dumps(B["reasons_among_images_run"]) + ".",
          "- Two different photos of one case (test A) were not run: the sample has one image per case (amendment 1).",
          "- A single photo never gets a category (baseline only).", "",
          "## Distance (no threshold chosen from these)", "",
          "| Set | 5 % | 25 % | 50 % | 75 % | 95 % |", "|---|---|---|---|---|---|"]
    L += [f"| {names[s]} | " + " | ".join(str(res['distance'][s][f'p{p}']) for p in (5, 25, 50, 75, 95)) + " |" for s in ("scin", "serial", "milk")]
    L += ["", f"AUROC of the distance, SCIN against ISIC serial {res['distance']['auroc_scin_vs_serial']:.3f}, against MILK10k "
          f"{res['distance']['auroc_scin_vs_milk']:.3f}.", "",
          "SCIN getting through, by shot type: " + "; ".join(f"{k} {pc(v)}" for k, v in res["scin_by_shot"].items()) + ".",
          "", f"Upload errors: {res['upload_errors']}. Full `/infer` check: {res['full_path_check']['images']} images matched; "
          f"clinical-labelled rejected {res['full_path_check']['clinical_label_rejected']}.", "",
          "Licence: SCIN Data Use License (`SCIN_LICENSE.txt`); no SCIN image is committed.", ""]
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
