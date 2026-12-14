"""Website parity, step 1 (D:/ml-venv). Rebuilds the photos of the 415 scored test timelines (scenario seed 10000) and
the category each one got in the paper evaluation, for both model versions. Writes only to training/data (git-ignored).

Every photo is simulated again with the seeds of build_sequences.py. The reference category repeats the rule of
System.safety() in evaluate_v2.py, which keeps only the counts; those counts must come out again or the script stops.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/parity/export_timelines.py
"""
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[k]) for k in (1, 2)]  # paper_v2, training/sequence

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import build_sequences as B  # noqa: E402
import evaluate_v2 as E  # noqa: E402
from common import IMG  # noqa: E402
from lib import (DATA, FROZEN, MIN_OUTLINE_CONFIDENCE, MIN_OUTLINE_PX, MODEL_DIR, MODEL_V2, OUT, WORK, load_json, save_json,  # noqa: E402
                 set_size)

PARITY = DATA / "parity"


def photos(job):
    image_id, melanoma, version, steps = job
    img = np.asarray(Image.open(IMG / f"{image_id}.jpg").convert("RGB"))
    mask = B.source_mask({"image_id": image_id}, img)
    rng = np.random.default_rng(zlib.crc32(f"{image_id}|{version}|s3".encode()))  # as build_sequences.run
    visits = list(B.simulate(img, mask, B.sequence_params(rng, version, melanoma), rng))
    np.savez(PARITY / "photos" / f"{image_id}.npz", photos=np.stack([visits[t]["img"] for t in steps]),
             months=np.array([visits[t]["month"] for t in steps]))


def reference(name, model_dir, visits, q, single, tau_ood, outline, expected):
    s = E.System(name, model_dir, visits, "test", q, single, tau_ood)
    df, c = s.run.data.df, s.meta["image_checks"]
    t1, t2 = s.meta["thresholds"]["t1"], s.meta["thresholds"]["t2"]
    checks = {"low_image_quality": ((df.glare > c["glare_max"]) | (df.sharpness < c["sharpness_min"])).to_numpy(),
              "out_of_distribution": (df.ood > tau_ood).to_numpy(), "registration_uncertain": (~df.reg_ok.astype(bool)).to_numpy()}
    ids, version, t, measured = (df[k].to_numpy() for k in ("image_id", "version", "t", "measured"))
    kept, _ = s.run.picks("test", 0)
    rows = []
    for o, d, what in zip(kept, s.decisions, s.truth):
        model = (["ambiguous_prediction"] if set_size(np.array([d.risk]), q)[0] != 1 else []) + (
            ["model_disagreement"] if d.disagreement > s.meta["tau_mi"] else [])
        photo = [k for k, bad in checks.items() if bad[o["kept"]].any()]
        seen = [outline[ids[r], version[r], int(t[r])] for r in o["rows"]]
        weak = any(conf < MIN_OUTLINE_CONFIDENCE or px < MIN_OUTLINE_PX for conf, px in seen) or not measured[o["rows"]].all()
        reasons = model + photo + (["segmentation_low_confidence"] if weak else [])
        rows.append(dict(image_id=o["image_id"], truth=what, version=str(version[o["rows"][0]]), t=[int(t[r]) for r in o["rows"]],
                         month=[float(df.month[r]) for r in o["rows"]], p_mel=[float(df.p_mel[r]) for r in o["rows"]],
                         measured=[bool(measured[r]) for r in o["rows"]], risk=d.risk, reasons=reasons,
                         stage="model" if model else "photo" if photo else "outline" if weak else None,
                         category=None if reasons else "routine_monitoring" if d.risk < t1 else "shortened_interval" if d.risk < t2
                         else "specialist_referral"))
    for kind, want in expected.items():
        got = [r for r in rows if kind in (r["truth"], "all lesions")]
        have = {"total": len(got), **{n: sum((r["category"] or "no_category") == n for r in got) for n in E.OUTCOMES}}
        if have != want:
            raise SystemExit(f"STOPPED: {name} reference, {kind}: {have} instead of {want}")
    print(name, "reference counts equal results.json; no category because of:", pd.Series([r["stage"] for r in rows]).value_counts().to_dict())
    return rows


def main():
    (PARITY / "photos").mkdir(parents=True, exist_ok=True)
    f, saved, outline = load_json(FROZEN), load_json(OUT / "results.json"), E.outline_table("test")
    tau_ood = load_json(MODEL_DIR / "classifier.json")["ood"]["tau_ood"]
    q1 = load_json(MODEL_DIR / "sequence.json")["conformal"]["q_hat"]
    out = {
        "v2": reference("v2", MODEL_V2, DATA / "visits_grouped.npz", f["conformal"]["quantiles"][f["conformal"]["chosen"]], f["single_visit"],
                        tau_ood, outline, saved["item3"]["v2"]["all_checks"]),
        "v0.1.0": reference("v0.1.0", MODEL_DIR, WORK / "visits.npz", {"stable": q1, "progressed": q1}, f["single_visit"], tau_ood,
                            outline, saved["item3"]["v1"]["all_checks"])}
    same = ("image_id", "version", "t", "month")
    assert [[r[k] for k in same] for r in out["v2"]] == [[r[k] for k in same] for r in out["v0.1.0"]]
    save_json(PARITY / "reference.json", out)
    jobs = [(r["image_id"], int(r["truth"].startswith("melanoma")), r["version"], r["t"]) for r in out["v2"]]
    with Pool(10) as pool:
        pool.map(photos, jobs, chunksize=4)
    for r in out["v2"]:
        assert np.allclose(np.load(PARITY / "photos" / f"{r['image_id']}.npz")["months"], r["month"], atol=1e-9)
    print(len(jobs), "timelines,", sum(len(j[3]) for j in jobs), "photos")


if __name__ == "__main__":
    main()
