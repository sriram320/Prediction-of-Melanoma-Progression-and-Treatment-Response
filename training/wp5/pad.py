"""WP5 rejector on PAD-UFES-20 (training/wp5/PROTOCOL_rejector.md, note of 24 Dec). Frozen model, scored once.

    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\pad.py list      # names, patient, diagnosis from the ISIC metadata
    backend\\.venv\\Scripts\\python.exe training\\wp5\\pad.py score
"""
import csv
import json
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

import rejector as r  # same folder: frozen model, embeddings (resumable), intervals

c = r.c
DATA = c.REPO / "training" / "data" / "datasets" / "pad_ufes_20"
LIST = c.WORK / "pad_list.csv"
RESULTS = r.OUT / "rejector_padufes.json"


def make_list():
    import pandas as pd

    m = pd.read_parquet(c.REPO / "training" / "data" / "isic_serial" / "meta" / "ISIC_metadata.parquet",
                        columns=["isic_id", "attribution", "patient_id", "diagnosis_1", "diagnosis_3"])
    p = m[m.attribution.fillna("").str.startswith("Federal University of Esp")].sort_values("isic_id")
    d = pd.DataFrame(dict(set="pad", name=p.isic_id, case=p.isic_id, unit=p.patient_id.fillna(p.isic_id),
                          dx=p.diagnosis_3.fillna(p.diagnosis_1), path=[str(DATA / f"{i}.jpg") for i in p.isic_id]))
    d.to_csv(LIST, index=False)
    r.say(f"PAD-UFES-20: {len(d)} images, {d.unit.nunique()} patients")


def score():
    if RESULTS.exists():
        raise SystemExit("PAD-UFES-20 has already been scored; it is not scored again")
    fz = json.loads(r.FROZEN.read_text(encoding="utf-8"))
    assert r.sha(r.MODEL) == fz["model_sha256"], "model file differs from the frozen checksum"
    dirty = subprocess.run(["git", "-C", str(c.REPO), "status", "--porcelain", "--", str(r.HERE / "PROTOCOL_rejector.md"), str(r.FROZEN)],
                           capture_output=True, text=True).stdout.strip()
    assert not dirty, "commit the protocol note before scoring"
    m = json.loads(r.MODEL.read_text(encoding="utf-8"))
    with open(LIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    got = r.embed("PAD-UFES", rows, parts=c.WORK / "pad_parts")
    E = np.stack([g[4] for g in got]).astype(float)
    z = (E - np.array(m["mean"])) / np.array(m["scale"])
    rejected = 1 / (1 + np.exp(-(z @ np.array(m["coef"]) + m["intercept"]))) > fz["cutoff"]
    unit, dx = np.array([x["unit"] for x in rows]), np.array([x["dx"] for x in rows])
    res = dict(frozen_sha256=fz["model_sha256"], cutoff=fz["cutoff"], images=len(rows), patients=int(len(set(unit))),
               rejected=r.share(rejected, unit), by_diagnosis={k: r.share(rejected[dx == k], unit[dx == k]) for k in sorted(set(dx))})

    through = [x for x, rj in zip(rows, rejected) if not rj]
    r.say(f"rejected {int(rejected.sum())} of {len(rows)}; running every other check on the {len(through)} that got through")
    others = []
    if through:
        with Pool(r.PROCS, initializer=c.start, maxtasksperchild=500) as pool:
            for x in pool.imap(c.single, through):
                others.append(x[0]["reasons"])
                if len(others) % 25 == 0 or len(others) == len(through):
                    r.say(f"other checks: {len(others)}/{len(through)}")
    reasons = {}
    for rs in others:
        for y in rs:
            reasons[y] = reasons.get(y, 0) + 1
    passed = [x for x, rs in zip(through, others) if not rs]
    res["got_through"] = dict(count=len(through), pass_every_other_check=len(passed), reasons=reasons,
                              passed_by_diagnosis={k: sum(x["dx"] == k for x in passed) for k in sorted(set(dx))})
    RESULTS.write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# WP5 rejector on PAD-UFES-20 (independent, scored once)", "",
         "Protocol: `training/wp5/PROTOCOL_rejector.md`, note of 24 Dec. Same frozen model and cut-off "
         f"({fz['cutoff']:.6f}); nothing fitted. Smartphone close-up photos of skin lesions, all \"should reject\".", "",
         f"{res['images']:,} images, {res['patients']:,} patients. Intervals: 95 %, by patient.", "",
         "| Diagnosis | Rejected | 95 % interval | Got through | Pass every other check |", "|---|---|---|---|---|"]
    for k, v in [("**All**", res["rejected"])] + list(res["by_diagnosis"].items()):
        n = res["got_through"]["pass_every_other_check"] if k == "**All**" else res["got_through"]["passed_by_diagnosis"][k]
        L.append(f"| {k} | {v['share']:.1%} ({v['count']:,}/{v['of']:,}) | {v['ci'][0]:.1%}-{v['ci'][1]:.1%} | {v['of'] - v['count']:,} | {n} |")
    L += ["", f"Reasons from the other checks among those that got through: {json.dumps(reasons)}.", "",
          "The website, the classifier, the rejector and every threshold are unchanged. No image is committed.", ""]
    (r.OUT / "rejector_padufes.md").write_text("\n".join(L), encoding="utf-8")
    for line in L[4:]:
        r.say(line)


if __name__ == "__main__":
    {"list": make_list, "score": score}[sys.argv[1]]()
