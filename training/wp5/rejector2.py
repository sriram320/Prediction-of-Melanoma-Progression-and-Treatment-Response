"""WP5 rejector version 2 (training/wp5/PROTOCOL_rejector_v2.md). Steps, in order:

    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\rejector2.py pick
    backend\\.venv\\Scripts\\python.exe training\\wp5\\rejector2.py embed      # MILK10k close-ups; the rest is saved already
    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\rejector2.py fit
    backend\\.venv\\Scripts\\python.exe training\\wp5\\rejector2.py score      # DDI + unused dermoscopy, ONCE, after the commit
    backend\\.venv\\Scripts\\python.exe training\\wp5\\rejector2.py rehearse   # score() on development images, version 1 model

DDI: nothing per image is written anywhere. Embeddings and scores stay in memory; only totals and groups are saved.
"""
import csv
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import rejector as r  # same folder: embeddings, intervals, version 1's files

c = r.c
SAMPLE, MODEL, FROZEN = c.WORK / "rejector2_sample.csv", c.WORK / "rejector2.json", r.HERE / "frozen_rejector_v2.json"
DDI = Path("D:/datasets/ddi")
PHOTOS = ("scin", "milk_clinical", "pad")
r.PROCS = 6  # speed only


def pick():
    import zipfile

    import pandas as pd

    man = pd.read_csv(c.WORK / "manifest.csv", dtype=str)
    v1 = pd.read_csv(r.SAMPLE, dtype=str)
    root = c.REPO / "training" / "data" / "datasets" / "milk10k"
    m = pd.read_csv(root / "MILK10k_Training_Metadata.csv", dtype=str)
    m = m[m.image_type == "clinical: close-up"]
    zp = root / "MILK10k_Training_Input.zip"
    with zipfile.ZipFile(zp) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}
    half = man[man["set"] == "milk"].set_index("unit").half
    m = m[m.lesion_id.map(half) == "dev"].sort_values("isic_id")
    rng = np.random.default_rng(0)
    x = m.iloc[np.sort(rng.choice(len(m), 2000, replace=False))]
    out = [pd.DataFrame(dict(set="milk_clinical", case=x.lesion_id, index="1", path=[f"{zp}::{names[i]}" for i in x.isic_id],
                             name=x.isic_id, shot="", unit=x.lesion_id, half="dev", role="train"))]
    used = set(v1[v1.role == "test"].name)
    for s in ("serial", "milk"):
        t = man[(man["set"] == s) & (man.half == "test") & ~man.name.isin(used)].sort_values("name")
        out.append(t.iloc[np.sort(rng.choice(len(t), 250, replace=False))].assign(role="test"))
    d = pd.concat(out, ignore_index=True)
    test_lesions = set(man[(man["set"] == "milk") & (man.half == "test")].unit)
    assert not set(d[d.role == "train"].unit) & test_lesions, "a close-up comes from a test-half lesion"
    d.to_csv(SAMPLE, index=False)
    r.say("version 2 sample: " + str(d.groupby(["role", "set"]).size().to_dict()))


def rows(role):
    with open(SAMPLE, newline="", encoding="utf-8") as f:
        return [x for x in csv.DictReader(f) if x["role"] == role]


def embed():
    r.embed("MILK10k close-ups", rows("train"), parts=c.WORK / "milk_clinical_parts")


def parts(folder):
    z = [np.load(f) for f in sorted((c.WORK / folder).glob("part_*.npz"))]
    return {k: np.concatenate([x[k] for x in z]) for k in ("set", "name", "unit", "emb")}


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    assert not FROZEN.exists(), "already frozen"
    src = [np.load(c.WORK / "rejector_train.npz"), parts("milk_clinical_parts"), parts("pad_parts")]
    X = np.concatenate([x["emb"] for x in src]).astype(float)
    s, name, unit = (np.concatenate([x[k] for x in src]) for k in ("set", "name", "unit"))
    n = {k: int((s == k).sum()) for k in PHOTOS + ("serial", "milk")}
    assert n == dict(scin=2000, milk_clinical=2000, pad=2298, serial=1000, milk=1000), n
    with open(c.WORK / "manifest.csv", newline="", encoding="utf-8") as f:
        test_units = {x["unit"] for x in csv.DictReader(f) if x["half"] == "test"}
    assert not set(unit) & test_units, "a training unit is in the test half"
    y = np.isin(s, PHOTOS).astype(int)
    make = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=20000, class_weight="balanced"))  # noqa: E731
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, unit))
    assert all(not set(unit[a]) & set(unit[b]) for a, b in folds)
    oof, auc = {}, {}
    for C in r.CS:
        o = np.zeros(len(y))
        for a, b in folds:
            o[b] = make(C).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        oof[C], auc[C] = o, float(roc_auc_score(y, o))
        r.say(f"version 2 fit: C={C} | cross-validation AUROC {auc[C]:.4f}")
    C = min(k for k in r.CS if auc[k] >= max(auc.values()) - 0.001)
    o = oof[C]
    cut = float(np.quantile(o[y == 0], 1 - r.MAX_DERM_REJECTED, method="higher"))
    rej = {k: float((o[s == k] > cut).mean()) for k in n}
    m = make(C).fit(X, y)
    sc, lr = m.steps[0][1], m.steps[1][1]
    MODEL.write_text(json.dumps(dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(),
                                     intercept=float(lr.intercept_[0]))), encoding="utf-8")
    FROZEN.write_text(json.dumps(dict(
        model="version 2: logistic regression on the v2 classifier embedding (8 views), balanced class weights", C=C, cutoff=cut,
        rule="reject when score > cut-off; cut-off = 99th percentile (higher) of out-of-fold dermoscopy scores",
        cv_auroc={str(k): v for k, v in auc.items()}, oof_rejected=rej, training_images=n,
        model_file="training/data/wp5/rejector2.json (git-ignored)", model_sha256=r.sha(MODEL)), indent=1), encoding="utf-8")
    r.say(f"version 2 frozen: C={C}, cut-off {cut:.6f}, out-of-fold rejected: " + ", ".join(f"{k} {v:.1%}" for k, v in rej.items()))


def ddi_rows():
    with open(DDI / "ddi_metadata.csv", newline="", encoding="utf-8") as f:
        d = [dict(set="ddi", name=x["DDI_file"], case=x["DDI_ID"], unit=x["DDI_ID"], path=str(DDI / x["DDI_file"]),
                  tone={"12": "Skin tone I-II", "34": "Skin tone III-IV", "56": "Skin tone V-VI"}[x["skin_tone"]],
                  status="Malignant" if x["malignant"].strip().lower() == "true" else "Benign") for x in csv.DictReader(f)]
    assert len(d) == 656 and len({x["name"] for x in d}) == 656 and all(Path(x["path"]).exists() for x in d)
    return d


def score(rehearse=False):
    out_dir = c.WORK / "rehearsal" if rehearse else r.OUT
    model, frozen = (r.MODEL, r.FROZEN) if rehearse else (MODEL, FROZEN)
    result = out_dir / "rejector_v2_test.json"
    if result.exists() and not rehearse:
        raise SystemExit("version 2 has already been scored on DDI; it is not scored again")
    fz = json.loads(frozen.read_text(encoding="utf-8"))
    assert r.sha(model) == fz["model_sha256"], "model file differs from the frozen checksum"
    dirty = subprocess.run(["git", "-C", str(c.REPO), "status", "--porcelain", "--", str(frozen), str(r.HERE / "PROTOCOL_rejector_v2.md")],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert rehearse or not dirty, "commit the frozen file and the protocol before scoring"
    if rehearse:   # development images only, no DDI
        dev = r.rows("train")
        photos = [dict(x, tone="Skin tone I-II" if i % 2 else "Skin tone V-VI", status="Benign" if i % 3 else "Malignant")
                  for i, x in enumerate([x for x in dev if x["set"] == "scin"][:6] + [x for x in dev if x["set"] == "milk"][:4])]
        derm = [x for x in dev if x["set"] == "serial"][:4] + [x for x in dev if x["set"] == "milk"][4:8]
    else:
        photos, derm = ddi_rows(), rows("test")
    m = json.loads(model.read_text(encoding="utf-8"))

    def scores(label, todo):   # no `parts`: nothing per image is saved
        E = np.stack([g[4] for g in r.embed(label, todo)]).astype(float)
        z = (E - np.array(m["mean"])) / np.array(m["scale"])
        return 1 / (1 + np.exp(-(z @ np.array(m["coef"]) + m["intercept"])))

    pd_, pp = scores("dermoscopy", derm), scores("DDI" if not rehearse else "rehearsal photos", photos)
    rd, rp = pd_ > fz["cutoff"], pp > fz["cutoff"]
    ds, du, pu = np.array([x["set"] for x in derm]), np.array([x["unit"] for x in derm]), np.array([x["unit"] for x in photos])
    groups = {"All": np.ones(len(photos), bool)}
    for key in ("tone", "status"):
        v = np.array([x[key] for x in photos])
        groups.update({k: v == k for k in sorted(set(v))})
    through = [i for i in range(len(photos)) if not rp[i]]
    r.say(f"photos rejected: {int(rp.sum())} of {len(photos)}; running every other check on the {len(through)} that got through")
    passes, reasons = np.zeros(len(photos), bool), {}
    if through:
        with Pool(r.PROCS, initializer=c.start, maxtasksperchild=500) as pool:
            for k, (i, x) in enumerate(zip(through, pool.imap(c.single, [photos[i] for i in through])), 1):
                rs = ["upload_error"] if "upload_error" in x[0] else x[0]["reasons"]
                passes[i] = not rs
                for y in rs:
                    reasons[y] = reasons.get(y, 0) + 1
                if k % 25 == 0 or k == len(through):
                    r.say(f"other checks: {k}/{len(through)}")
    auroc = float(np.mean([(pp > d).mean() + 0.5 * (pp == d).mean() for d in pd_]))
    res = dict(frozen_sha256=fz["model_sha256"], cutoff=fz["cutoff"], auroc_photos_vs_dermoscopy=auroc,
               photos={k: dict(rejected=r.share(rp[g], pu[g]), got_through=int((~rp & g).sum()), pass_every_other_check=r.share(passes[g], pu[g]))
                       for k, g in groups.items()},
               other_check_reasons=reasons,
               dermoscopy_rejected={"ISIC serial": r.share(rd[ds == "serial"], du[ds == "serial"]),
                                    "MILK10k": r.share(rd[ds == "milk"], du[ds == "milk"]), "All dermoscopy": r.share(rd, du)})
    out_dir.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda x: f"{x['share']:.1%} ({x['count']}/{x['of']}) | {x['ci'][0]:.1%}-{x['ci'][1]:.1%}"  # noqa: E731
    L = ["# WP5 rejector version 2: final test, scored once", "",
         "Protocol: `training/wp5/PROTOCOL_rejector_v2.md`. Model and cut-off committed before scoring "
         f"(`frozen_rejector_v2.json`: C = {fz['C']}, cut-off {fz['cutoff']:.6f}).", "",
         "## DDI photos (should reject)", "", "| Group | Rejected | 95 % interval | Got through | Pass every other check | 95 % interval |",
         "|---|---|---|---|---|---|"]
    L += [f"| {k} | {f(v['rejected'])} | {v['got_through']} | {f(v['pass_every_other_check'])} |" for k, v in res["photos"].items()]
    L += ["", "DDI has no patient ID: these intervals are by image and are probably narrower than they should be.",
          f"Reasons from the other checks among those that got through: {json.dumps(reasons)}.", "",
          "## Dermoscopy not used before (should accept)", "", "| Set | Rejected | 95 % interval |", "|---|---|---|"]
    L += [f"| {k} | {f(v)} |" for k, v in res["dermoscopy_rejected"].items()]
    L += ["", f"AUROC of the score, DDI against dermoscopy: {auroc:.4f}.", "",
          "Training out-of-fold rejected: " + ", ".join(f"{k} {v:.1%}" for k, v in fz["oof_rejected"].items()) + ".", "",
          "DDI: Stanford University School of Medicine Dataset Research Use Agreement (accepted 24 Dec 2026). Totals and group "
          "results only; no image, metadata row or per-image result is stored or committed.",
          "The website, the classifier, version 1 and every threshold are unchanged.", ""]
    (out_dir / "rejector_v2_test.md").write_text("\n".join(L), encoding="utf-8")
    for line in L[4:]:
        r.say(line)


if __name__ == "__main__":
    {"pick": pick, "embed": embed, "fit": fit, "score": score, "rehearse": lambda: score(True)}[sys.argv[1]]()
