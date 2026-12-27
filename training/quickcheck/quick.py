"""Quick check (training/quickcheck/PROTOCOL.md). Steps, in order:

    D:\\ml-venv\\Scripts\\python.exe training\\quickcheck\\quick.py pick
    backend\\.venv\\Scripts\\python.exe training\\quickcheck\\quick.py embed     # resumable
    D:\\ml-venv\\Scripts\\python.exe training\\quickcheck\\quick.py fit          # model, cut-offs, source check, freeze
    backend\\.venv\\Scripts\\python.exe training\\quickcheck\\quick.py score     # test sets, ONCE (commit frozen.json first)

DDI: nothing per image is written anywhere. Embeddings and scores stay in memory; only totals and groups are saved.
"""
import ast
import csv
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "training" / "data"
WORK, SETS, WP5 = DATA / "quickcheck", DATA / "datasets", DATA / "wp5"
MODELS = REPO / "ml_service" / "models"
V2 = MODELS / "melanotrack-longitudinal" / "v2"
MODEL, FROZEN = MODELS / "melanotrack-quickcheck" / "v1" / "quickcheck.json", HERE / "frozen.json"
OUT = REPO / "results" / "quickcheck_2026-12-25"
DDI, NONSKIN = Path("D:/datasets/ddi"), Path("D:/datasets/nonskin")
CS, PROCS = (0.001, 0.01, 0.1, 1.0), 6
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
CANCER = re.compile(r"melanoma|carcinoma|\bscc|\bbcc|cancer|lymphoma|sarcoma|paget|neoplasm|malignan|metast|actinic keratosis|keratoacanthoma|"
                    r"lymphomatoid|leuka?emia|bowen|merkel|mycosis fungoides", re.I)
LESION = re.compile(r"nevus|naevus|sk/isk|seborrheic keratosis|angioma|dermatofibroma|cyst|lentigo|acrochordon|skin tag|fibroma|lipoma|"
                    r"porokeratosis|tumou?r|adnexal|keloid|hyperplasia|pyogenic granuloma|acanthoma|\bmole", re.I)


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(DATA / "logs" / "quickcheck.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def runtime():
    """ml_service/app/quickcheck.py, the code the website runs."""
    spec = importlib.util.spec_from_file_location("quickcheck_runtime", REPO / "ml_service" / "app" / "quickcheck.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ pick (ml-venv: pandas)
def pick():
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []

    def add(set_, name, unit, cls, path, role):
        rows.append(dict(set=set_, name=name, unit=unit, cls=cls, path=str(path), role=role))

    pad = pd.read_csv(WP5 / "pad_list.csv", dtype=str)
    kind = {"Basal cell carcinoma": "doctor", "Squamous cell carcinoma, NOS": "doctor", "Melanoma, NOS": "doctor", "Nevus": "benign",
            "Seborrheic keratosis": "benign", "Solar or actinic keratosis": "ak"}
    for x in pad.itertuples():
        add("pad", x.name, x.unit, kind[x.dx], x.path, "check" if kind[x.dx] == "ak" else "train")

    root = SETS / "milk10k"
    zp = root / "MILK10k_Training_Input.zip"
    with zipfile.ZipFile(zp) as z:
        files = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}
    m = pd.read_csv(root / "MILK10k_Training_Metadata.csv", dtype=str)
    gt = pd.read_csv(root / "MILK10k_Training_GroundTruth.csv").set_index("lesion_id").idxmax(axis=1)
    full = pd.read_csv(root / "MILK10k_Training_Supplement.csv", dtype=str).set_index("isic_id").diagnosis_full
    man = pd.read_csv(WP5 / "manifest.csv", dtype=str)
    half = man[man["set"] == "milk"].set_index("unit").half
    code = dict(MEL="doctor", BCC="doctor", SCCKA="doctor", MAL_OTH="doctor", INF="other", NV="benign", BKL="benign", DF="benign", VASC="benign", BEN_OTH="benign")
    for x in m.itertuples():
        g = gt[x.lesion_id]
        cls = code.get(g) or ("ak" if "actinic" in full[x.isic_id].lower() else "doctor")  # AKIEC = actinic keratosis or Bowen's
        path = f"{zp}::{files[x.isic_id]}"
        if x.image_type == "clinical: close-up":
            add("milk_clinical", x.isic_id, x.lesion_id, cls, path, "check" if cls == "ak" else "train")
        else:
            rows.append(dict(set="milk_derm", name=x.isic_id, unit=x.lesion_id, cls=cls, path=path, role=half[x.lesion_id], dx=g if g != "AKIEC" else ("AK" if cls == "ak" else "SCCKA")))

    scin = man[man["set"] == "scin"].sort_values(["case", "index"])
    images = {k: g for k, g in scin.groupby("case")}
    used = set(np.load(WP5 / "rejector_train.npz")["name"])
    lab = pd.read_csv(SETS / "scin" / "scin_labels.csv", dtype=str).sort_values("case_id")
    other, groups = [], {"scin_cancer": [], "scin_lesion": []}
    for x in lab.itertuples():
        d = ast.literal_eval(x.weighted_skin_condition_label) if isinstance(x.weighted_skin_condition_label, str) else {}
        if not d or x.case_id not in images:
            continue
        if any(CANCER.search(k) for k in d):
            groups["scin_cancer"].append(x.case_id)
        elif any(LESION.search(k) for k in d):
            groups["scin_lesion"].append(x.case_id)
        else:
            other.append(x.case_id)
    # one photo can belong to several cases (same unit): a unit counts once, and never in training when it is in the source check
    unit = scin.drop_duplicates("case").set_index("case").unit
    checked = {unit[k] for g in groups.values() for k in g}
    other = [k for k in pd.Series(other)[~pd.Series(other).map(unit).duplicated().values] if unit[k] not in checked]
    for k, g in groups.items():
        g = pd.Series(g)
        groups[k] = list(g[~g.map(unit).duplicated().values])
    groups["scin_lesion"] = [k for k in groups["scin_lesion"] if unit[k] not in {unit[c] for c in groups["scin_cancer"]}]
    # the 2,000 cases are random; an image that already has a saved embedding is preferred within a case
    for case in rng.choice(np.array(other), min(2000, len(other)), replace=False):
        g = images[case]
        have = g[g.name.isin(used)]
        r = have.iloc[0] if len(have) else g.iloc[int(rng.integers(len(g)))]
        add("scin", r["name"], r.unit, "other", r.path, "train")
    for k, cases in groups.items():
        for case in cases:
            r = images[case].iloc[0]
            add(k, r["name"], r.unit, "check", r.path, "check")

    v1 = pd.read_csv(WP5 / "rejector_sample.csv", dtype=str)
    for s in ("milk", "serial"):
        t = v1[(v1.role == "train") & (v1["set"] == s)].sort_values("name")
        for x in t.iloc[np.sort(rng.choice(len(t), 500, replace=False))].itertuples():
            add("skin_" + s, x.name, x.unit, "derm", x.path, "train")

    v3 = pd.read_csv(DATA / "v3" / "images.csv")
    v3 = v3[(v3.split == "calibration") & (v3.label == 0)].sort_values(["lesion_id", "day", "isic_id"]).groupby("lesion_id").tail(1)
    for x in v3.iloc[np.sort(rng.choice(len(v3), 500, replace=False))].itertuples():
        add("moles", x.isic_id, x.patient_id, "benign", x.path, "test")

    cal = sorted(p for p in (NONSKIN / "101_ObjectCategories").glob("*/*.jpg")
                 if p.parent.name not in ("BACKGROUND_Google", "Faces", "Faces_easy"))
    for k in np.sort(rng.choice(len(cal), 1000, replace=False)):
        add("caltech", f"{cal[k].parent.name}/{cal[k].name}", cal[k].parent.name, "notskin", cal[k], "train")
    for p in sorted((NONSKIN / "coco").glob("*.jpg")):
        add("coco", p.name, p.name, "notskin", p, "test")

    d = pd.DataFrame(rows)
    assert not d.duplicated(["set", "name"]).any(), d[d.duplicated(["set", "name"])].head()
    WORK.mkdir(parents=True, exist_ok=True)
    d.to_csv(WORK / "sample.csv", index=False)
    say("sample:\n" + d.groupby(["set", "role", "cls"]).size().to_string())
    say(f"SCIN cases that could be used as 'other': {len(other)}")


def sample():
    with open(WORK / "sample.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ classifier outputs (backend venv)
web, ZIPS = {}, {}


def start():
    import cv2

    cv2.setNumThreads(1)
    logging.disable(logging.INFO)
    folder = REPO / "ml_service" / "app"
    spec = importlib.util.spec_from_file_location("mlsvc", folder / "__init__.py", submodule_search_locations=[str(folder)])
    sys.modules["mlsvc"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["mlsvc"])
    sys.path.insert(0, str(REPO / "backend"))
    os.chdir(REPO / "backend")
    from app.services import imaging

    vision = importlib.import_module("mlsvc.longitudinal.vision").Vision(V2, threads=1)
    vision.seg = None  # outlines are not needed here; frees memory
    web.update(vision=vision, imaging=imaging, decode=importlib.import_module("mlsvc.main")._decode)


def read(path):
    if "::" in path:
        z, n = path.split("::")
        if z not in ZIPS:
            ZIPS[z] = zipfile.ZipFile(z)
        return ZIPS[z].read(n)
    return Path(path).read_bytes()


def encode(row):
    """(set, name, embedding, logits, quality warning) of one photo, cleaned and decoded as the website does it."""
    raw, im = read(row["path"]), web["imaging"]
    p = im.prepare_scan(raw, im.sniff_mime(raw))
    logits, emb, _ = web["vision"].encode(web["decode"](p.data), 8)
    return row["set"], row["name"], emb.mean(0).astype(np.float32), logits.mean(0).astype(np.float32), bool(p.quality_flags)


def run(label, todo, parts=None):
    got, batch, t0, last = [], [], time.time(), 0.0
    with Pool(PROCS, initializer=start) as pool:
        for r in pool.imap(encode, todo, chunksize=4):
            got.append(r)
            batch.append(r)
            if parts and (len(batch) >= 200 or len(got) == len(todo)):
                n = len(list(parts.glob("part_*.npz")))
                np.savez(parts / f"part_{n:03d}.npz", set=[g[0] for g in batch], name=[g[1] for g in batch], emb=np.stack([g[2] for g in batch]),
                         logits=np.stack([g[3] for g in batch]), flag=[g[4] for g in batch])
                batch = []
            if time.time() - last >= 10 or len(got) == len(todo):
                left = (time.time() - t0) / len(got) * (len(todo) - len(got))
                say(f"{label}: {len(got):,}/{len(todo):,} | {len(got) / (time.time() - t0):.1f}/s | time left {int(left // 60)}m {int(left % 60):02d}s")
                last = time.time()
    return got


def saved_embeddings():
    """Embeddings kept from the rejector work: the same classifier, views and cleaning (checked in embed())."""
    out = {}
    z = np.load(WP5 / "rejector_train.npz")
    for s, n, e in zip(z["set"], z["name"], z["emb"]):
        out[{"scin": "scin", "milk": "skin_milk", "serial": "skin_serial"}[str(s)], str(n)] = e
    for folder, s in (("milk_clinical_parts", "milk_clinical"), ("pad_parts", "pad")):
        for f in sorted((WP5 / folder).glob("part_*.npz")):
            z = np.load(f)
            out.update({(s, str(n)): e for n, e in zip(z["name"], z["emb"])})
    return out


def load():
    out = {k: (e, None, None) for k, e in saved_embeddings().items()}
    for f in sorted((WORK / "parts").glob("part_*.npz")):
        z = np.load(f)
        out.update({(str(s), str(n)): (e, g, bool(q)) for s, n, e, g, q in zip(z["set"], z["name"], z["emb"], z["logits"], z["flag"])})
    return out


def embed():
    """Everything but the final test pictures (the MILK10k test half, the ordinary moles and COCO wait for score())."""
    parts = WORK / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    rows, have = [r for r in sample() if r["role"] != "test"], load()
    old = saved_embeddings()
    again = [next(r for r in rows if (r["set"], r["name"]) in old and r["set"] == s) for s in ("scin", "skin_milk", "skin_serial", "milk_clinical", "pad")]
    worst = max(float(np.abs(g[2] - old[g[0], g[1]]).max()) for g in run("check of saved embeddings", again))
    say(f"saved embeddings recomputed for 5 photos: largest difference {worst:.2g}")
    assert worst < 1e-3
    todo = [r for r in rows if (r["set"], r["name"]) not in have]
    say(f"{len(rows):,} photos, {len(rows) - len(todo):,} already done")
    if todo:
        run("classifier", todo, parts)
    say("ALL EMBEDDINGS DONE")


# ------------------------------------------------------------------ fit and freeze (ml-venv: scikit-learn)
def auroc(pos, neg):
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    assert not FROZEN.exists(), "already frozen"
    q, have = runtime(), load()
    rows = [r for r in sample() if r["role"] != "test"]
    missing = [r for r in rows if (r["set"], r["name"]) not in have]
    assert not missing, f"{len(missing)} photos have no embedding yet"

    def take(keep):
        x = [r for r in rows if keep(r)]
        return (np.stack([have[r["set"], r["name"]][0] for r in x]).astype(float), *(np.array([r[k] for r in x]) for k in ("set", "cls", "unit")))

    export = lambda m: dict(mean=m[0].mean_.tolist(), scale=m[0].scale_.tolist(), coef=m[1].coef_.tolist(), intercept=m[1].intercept_.tolist())  # noqa: E731

    # --- phone photos: needs a doctor / benign lesion / other
    X, S, y, U = take(lambda r: r["role"] == "train" and r["set"] in ("pad", "milk_clinical", "scin"))
    Y = np.array([q.CLASSES.index(k) for k in y])

    def weights(idx):
        w = np.zeros(len(idx))
        for c in range(3):
            groups = [g for g in ((S[idx] == s) & (Y[idx] == c) for s in ("pad", "milk_clinical")) if g.any()] if c < 2 else [Y[idx] == c]
            for g in groups:
                w[g] = 1 / len(groups) / g.sum()
        return w * len(idx) / w.sum()

    def phone(C, idx):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=20000))
        return m.fit(X[idx], Y[idx], logisticregression__sample_weight=weights(idx))

    strat = np.array([f"{a}{b}" for a, b in zip(S, y)])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, strat, U))
    assert all(not set(U[a]) & set(U[b]) for a, b in folds)
    within = lambda p, s: auroc(p[(S == s) & (Y == 0), 0], p[(S == s) & (Y == 1), 0])  # noqa: E731
    oof, cv = {}, {}
    for C in CS:
        p = np.zeros((len(Y), 3))
        for a, b in folds:
            p[b] = phone(C, a).predict_proba(X[b])
        oof[C], cv[C] = p, {s: within(p, s) for s in ("pad", "milk_clinical")}
        say(f"phone model C={C}: within-source cross-validation AUROC PAD {cv[C]['pad']:.3f}, MILK10k {cv[C]['milk_clinical']:.3f}")
    mean = {C: np.mean(list(cv[C].values())) for C in CS}
    C = min(k for k in CS if mean[k] >= max(mean.values()) - 0.001)
    p = oof[C]
    cancers = {s: p[(S == s) & (Y == 0)] for s in ("pad", "milk_clinical")}
    t_doctor = min(float(np.quantile(v[:, 0], 0.10, method="lower")) for v in cancers.values())
    # the lowest P(other) that lets at most 1 % of each source's cancers through
    t_other = max(float(np.nextafter(np.quantile(np.where(v[:, 0] >= t_doctor, -1.0, v[:, 2]), 0.99, method="higher"), 2)) for v in cancers.values())
    t_other = max(t_other, 0.0)

    leave = {}
    for held, other in (("pad", "milk_clinical"), ("milk_clinical", "pad")):
        z = phone(C, np.flatnonzero(S != held)).predict_proba(X[S == held])
        leave[f"trained without {held}, tested on it"] = auroc(z[Y[S == held] == 0, 0], z[Y[S == held] == 1, 0])

    # --- not a skin photo
    Xn, Sn, _, Un = take(lambda r: r["role"] == "train" and r["set"] != "milk_derm")
    yn = (Sn == "caltech").astype(int)
    make = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=20000, class_weight="balanced"))  # noqa: E731
    nf = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xn, Sn, Un))
    on, an = {}, {}
    for c in CS:
        o = np.zeros(len(yn))
        for a, b in nf:
            o[b] = make(c).fit(Xn[a], yn[a]).predict_proba(Xn[b])[:, 1]
        on[c], an[c] = o, auroc(o[yn == 1], o[yn == 0])
        say(f"not-a-skin-photo C={c}: cross-validation AUROC {an[c]:.4f}")
    Cn = min(k for k in CS if an[k] >= max(an.values()) - 0.001)
    skin_sets = sorted(set(Sn) - {"caltech"})
    t_skin = max(float(np.quantile(on[Cn][Sn == s], 0.99, method="higher")) for s in skin_sets)

    # --- dermoscopy cut-off, MILK10k development half
    meta = json.loads((V2 / "classifier.json").read_text(encoding="utf-8"))
    classes, temp = meta["outputs"]["logits"]["classes"], float(meta["temperature"])
    dev = [r for r in rows if r["set"] == "milk_derm"]
    d = q.dermoscopy_score(np.stack([have["milk_derm", r["name"]][1] for r in dev]), classes, temp)
    dc = np.array([r["cls"] for r in dev])
    t_derm = float(np.quantile(d[dc == "doctor"], 0.10, method="lower"))

    final = phone(C, np.arange(len(Y)))
    model = dict(phone=export(final), not_skin=export(make(Cn).fit(Xn, yn)), cutoffs=dict(doctor=t_doctor, other=t_other, not_skin=t_skin, dermoscopy=t_derm))
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_text(json.dumps(model), encoding="utf-8")
    assert np.allclose(q.phone_probabilities(model["phone"], X[:50]), final.predict_proba(X[:50]), atol=1e-9)

    # --- the source check, and what the frozen model answers on photos kept out of training
    def answers(keep):
        x = [r for r in rows if keep(r)]
        got = [q.decide(model, dict(phone=True, other=True, dermoscopy=True), q.PHONE, have[r["set"], r["name"]][0], np.zeros(9), classes, temp, False,
                        bool(have[r["set"], r["name"]][2]))[0] for r in x]
        return {k: got.count(k) for k in (q.SEE, q.OTHER, q.CANNOT, q.NOT_SKIN)}

    check = {"SCIN cases with a possible cancer or pre-cancer": answers(lambda r: r["set"] == "scin_cancer"),
             "SCIN cases with a possible benign lesion": answers(lambda r: r["set"] == "scin_lesion"),
             "PAD actinic keratosis": answers(lambda r: r["set"] == "pad" and r["cls"] == "ak"),
             "MILK10k actinic keratosis": answers(lambda r: r["set"] == "milk_clinical" and r["cls"] == "ak")}
    c = check["SCIN cases with a possible cancer or pre-cancer"]
    share = c[q.OTHER] / sum(c.values())
    see = p[:, 0] >= t_doctor
    say_other = ~see & (p[:, 2] >= t_other)
    frozen = dict(
        model_file="ml_service/models/melanotrack-quickcheck/v1/quickcheck.json (git-ignored)", model_sha256=sha(MODEL), cutoffs=model["cutoffs"],
        phone=dict(C=C, training_photos={k: int((strat == k).sum()) for k in sorted(set(strat))},
                   within_source_auroc={str(k): v for k, v in cv.items()}, leave_one_source_out_auroc=leave,
                   out_of_fold={f"{s} {q.CLASSES[k]}": dict(n=int(g.sum()), see_a_dermatologist=float(see[g].mean()), other_skin_problem=float(say_other[g].mean()))
                                for s in ("pad", "milk_clinical", "scin") for k in range(3) for g in [(S == s) & (Y == k)] if g.any()}),
        not_skin=dict(C=Cn, cv_auroc={str(k): v for k, v in an.items()}, out_of_fold_refused={s: float((on[Cn][Sn == s] > t_skin).mean()) for s in skin_sets + ["caltech"]}),
        dermoscopy=dict(development_half={k: dict(n=int((dc == k).sum()), at_or_above=float((d[dc == k] >= t_derm).mean())) for k in ("doctor", "benign", "ak", "other")},
                        auroc=auroc(d[dc == "doctor"], d[dc == "benign"])),
        kept_out_of_training=check, source_check=dict(answered_other=share, limit=0.10, other_answer_stays_on=bool(share <= 0.10)))
    FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    say("frozen:\n" + json.dumps(frozen, indent=1))


# ------------------------------------------------------------------ the one scoring (backend venv)
def interval(fn, units, n=2000):
    """95 % interval of fn(indices), resampling units."""
    rng, groups = np.random.default_rng(0), {}
    for i, u in enumerate(units):
        groups.setdefault(u, []).append(i)
    g = [np.array(v) for v in groups.values()]
    v = [fn(np.concatenate([g[k] for k in rng.integers(len(g), size=len(g))])) for _ in range(n)]
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def share(hit, units):
    hit = np.asarray(hit, float)
    return dict(count=int(hit.sum()), of=len(hit), share=float(hit.mean()), ci=interval(lambda i: hit[i].mean(), units)) if len(hit) else None


def separation(p, bad, good, units):
    def f(i):
        a, b = p[i][bad[i]], p[i][good[i]]
        return auroc(a, b) if len(a) and len(b) else np.nan
    return dict(auroc=f(np.arange(len(p))), ci=interval(f, units), n=[int(bad.sum()), int(good.sum())])


def ddi_rows():
    with open(DDI / "ddi_metadata.csv", newline="", encoding="utf-8") as f:
        d = [dict(set="ddi", name=x["DDI_file"], unit=x["DDI_ID"], path=str(DDI / x["DDI_file"]),
                  tone={"12": "Skin tone I-II", "34": "Skin tone III-IV", "56": "Skin tone V-VI"}[x["skin_tone"]],
                  malignant=x["malignant"].strip().lower() == "true", melanoma="melanoma" in x["disease"].lower()) for x in csv.DictReader(f)]
    assert len(d) == 656 and all(Path(x["path"]).exists() for x in d)
    return d


def score(rehearse=False):
    out = WORK / "rehearsal" if rehearse else OUT
    if (out / "results.json").exists() and not rehearse:
        raise SystemExit("the test sets have already been scored; they are not scored again")
    q, model, frozen = runtime(), json.loads(MODEL.read_text(encoding="utf-8")), json.loads(FROZEN.read_text(encoding="utf-8"))
    assert sha(MODEL) == frozen["model_sha256"], "the model file is not the frozen one"
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(HERE), "ml_service/app", "backend/app"], capture_output=True, text=True, check=True).stdout.strip()
    assert rehearse or not dirty, "commit everything before scoring:\n" + dirty
    rows = sample()
    if rehearse:   # development photos in the place of every test set; no test picture is read
        dev = [r for r in rows if r["role"] == "train"]
        ddi = [dict(r, tone=f"Skin tone {'I-II' if i % 2 else 'V-VI'}", malignant=r["cls"] == "doctor", melanoma=i % 5 == 0 and r["cls"] == "doctor")
               for i, r in enumerate([r for r in dev if r["set"] == "pad"][:14])]
        derm = [r for r in rows if r["set"] == "milk_derm" and r["role"] == "dev"][:24]
        moles, coco = [r for r in dev if r["set"] == "skin_serial"][:6], [r for r in dev if r["set"] == "caltech"][:6]
    else:
        ddi, derm = ddi_rows(), [r for r in rows if r["set"] == "milk_derm" and r["role"] == "test"]
        moles, coco = [r for r in rows if r["set"] == "moles"], [r for r in rows if r["set"] == "coco"]
    got = run("test sets", ddi + derm + moles + coco)   # nothing per photo is saved
    spec = importlib.util.spec_from_file_location("rejector_runtime", REPO / "ml_service" / "app" / "longitudinal" / "rejector.py")
    rej = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rej)
    rejector = rej.Rejector(V2)
    meta = json.loads((V2 / "classifier.json").read_text(encoding="utf-8"))
    classes, temp = meta["outputs"]["logits"]["classes"], float(meta["temperature"])
    cuts, parts, k = model["cutoffs"], [], 0
    for s in (ddi, derm, moles, coco):
        parts.append((np.stack([g[2] for g in got[k:k + len(s)]]), np.stack([g[3] for g in got[k:k + len(s)]]), [g[4] for g in got[k:k + len(s)]]))
        k += len(s)
    order = (q.SEE, q.OTHER, q.CANNOT, q.NOT_SKIN)

    def answers(part, kind, shown):
        return np.array([q.decide(model, shown, kind, e, g, classes, temp, rejector.rejects(e), f)[0] for e, g, f in zip(*part)])

    # --- DDI
    E, _, _ = parts[0]
    unit = np.array([r["unit"] for r in ddi])
    bad, mel = np.array([r["malignant"] for r in ddi]), np.array([r["melanoma"] for r in ddi])
    p = q.phone_probabilities(model["phone"], E)[:, 0]
    a = answers(parts[0], q.PHONE, dict(phone=True, other=frozen["source_check"]["other_answer_stays_on"], dermoscopy=True))
    phone = {}
    for name in ["All", *sorted({r["tone"] for r in ddi})]:
        g = np.ones(len(ddi), bool) if name == "All" else np.array([r["tone"] == name for r in ddi])
        phone[name] = dict(malignant_vs_benign=separation(p[g], bad[g], ~bad[g], unit[g]), melanoma_vs_benign=separation(p[g], mel[g], ~bad[g], unit[g]),
                           cancers_caught=share(a[g & bad] == q.SEE, unit[g & bad]), melanomas_caught=share(a[g & mel] == q.SEE, unit[g & mel]),
                           false_alarms=share(a[g & ~bad] == q.SEE, unit[g & ~bad]),
                           answers_cancer={x: int((a[g & bad] == x).sum()) for x in order}, answers_benign={x: int((a[g & ~bad] == x).sum()) for x in order},
                           wrongly_not_skin=share(a[g] == q.NOT_SKIN, unit[g]))
    low = phone["All"]["malignant_vs_benign"]["ci"][0]
    other_share = float((a[bad] == q.OTHER).mean())

    # --- dermoscopy
    _, G, _ = parts[1]
    du, dc, dx = (np.array([r[k] for r in derm]) for k in ("unit", "cls", "dx"))
    s = q.dermoscopy_score(G, classes, temp)
    b = answers(parts[1], q.DERMOSCOPY, dict(phone=True, other=True, dermoscopy=True))
    kinds = dict(MEL="melanoma", BCC="basal cell carcinoma", SCCKA="squamous cell carcinoma, keratoacanthoma, Bowen's disease", MAL_OTH="other malignant",
                 NV="nevus", BKL="benign keratosis", DF="dermatofibroma", VASC="vascular", BEN_OTH="other benign", AK="actinic keratosis", INF="inflammatory or infectious")
    dermoscopy = dict(cancer_vs_benign=separation(s, dc == "doctor", dc == "benign", du), cancers_caught=share(b[dc == "doctor"] == q.SEE, du[dc == "doctor"]),
                      false_alarms=share(b[dc == "benign"] == q.SEE, du[dc == "benign"]),
                      by_diagnosis={v: share(b[dx == k] == q.SEE, du[dx == k]) for k, v in kinds.items() if (dx == k).any()},
                      answers={v: {x: int((b[dc == c] == x).sum()) for x in order} for c, v in (("doctor", "cancer"), ("benign", "benign lesion"))},
                      refused_as_not_dermoscopy=int(sum(rejector.rejects(e) for e in parts[1][0])))
    mb = answers(parts[2], q.DERMOSCOPY, dict(phone=True, other=True, dermoscopy=True))
    dermoscopy["ordinary_moles_false_alarms"] = share(mb == q.SEE, np.array([r["unit"] for r in moles]))
    # --- not skin
    cu = np.array([r["unit"] for r in coco])
    cp, cd = (answers(parts[3], k, dict(phone=True, other=True, dermoscopy=True)) for k in (q.PHONE, q.DERMOSCOPY))
    notskin = {"chosen as phone photo": dict(refused=share(cp == q.NOT_SKIN, cu), answers={x: int((cp == x).sum()) for x in order}),
               "chosen as dermoscopy": dict(refused=share(cd == q.NOT_SKIN, cu), answers={x: int((cd == x).sum()) for x in order})}

    shown = dict(phone=low > 0.70, other=bool(low > 0.70 and frozen["source_check"]["other_answer_stays_on"] and other_share <= 0.05),
                 dermoscopy=dermoscopy["cancer_vs_benign"]["ci"][0] > 0.70)
    res = dict(model_sha256=frozen["model_sha256"], cutoffs=cuts, phone_ddi=phone, ddi_cancers_answered_other=other_share, dermoscopy_milk10k_test=dermoscopy,
               not_skin_coco=notskin, shown=shown)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write(res, frozen, out / "results.md")
    say("SCORED ONCE. Shown on the page: " + json.dumps(shown))


def write(r, fz, path):
    pc = lambda x: "none" if x is None else f"{x['share']:.1%} ({x['count']}/{x['of']}; {x['ci'][0]:.1%} to {x['ci'][1]:.1%})"  # noqa: E731
    au = lambda x: f"{x['auroc']:.3f} ({x['ci'][0]:.3f} to {x['ci'][1]:.3f})"  # noqa: E731
    yes = lambda x: "shown" if x else "NOT shown"  # noqa: E731
    d, m, sc = r["phone_ddi"], r["dermoscopy_milk10k_test"], fz["source_check"]
    L = ["# Quick check: test results, scored once", "",
         "Protocol: `training/quickcheck/PROTOCOL.md`. Model and cut-offs were committed before scoring (`training/quickcheck/frozen.json`). Intervals: 95 %.", "",
         "## What the page shows", "", f"- Phone photos, cancer answer: **{yes(r['shown']['phone'])}** (rule: lower limit of the DDI AUROC above 0.70; it is {d['All']['malignant_vs_benign']['ci'][0]:.3f}).",
         f"- \"Looks like another skin problem\": **{yes(r['shown']['other'])}** (source check: {sc['answered_other']:.1%} of the held-out SCIN cases with a possible cancer got it, limit 10 %; "
         f"DDI cancers that got it: {r['ddi_cancers_answered_other']:.1%}, limit 5 %).",
         f"- Dermoscopy photos, cancer answer: **{yes(r['shown']['dermoscopy'])}** (lower limit {m['cancer_vs_benign']['ci'][0]:.3f}).", "",
         "## Phone photos: DDI, never trained on", "", "What the phone model answers, whether or not the page shows it.", "",
         "| Group | AUROC, malignant against benign | Cancers caught | Melanomas caught | False alarms, benign | Wrongly \"not a skin photo\" |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {au(v['malignant_vs_benign'])} | {pc(v['cancers_caught'])} | {pc(v['melanomas_caught'])} | {pc(v['false_alarms'])} | {pc(v['wrongly_not_skin'])} |" for k, v in d.items()]
    L += ["", f"Melanoma against benign, all skin tones: AUROC {au(d['All']['melanoma_vs_benign'])}.", "",
          "DDI has no patient ID, so these intervals are by image and probably too narrow. DDI was used once before, to test the dermoscopy rejector.", "",
          "**Sources confound classes:** in training nearly all \"other\" photos came from SCIN and all lesions from PAD-UFES-20 and MILK10k.", "",
          "| Trained without one source, tested on it | AUROC |", "|---|---|"]
    L += [f"| {k.replace('milk_clinical', 'MILK10k').replace('pad', 'PAD-UFES-20')} | {v:.3f} |" for k, v in fz["phone"]["leave_one_source_out_auroc"].items()]
    L += ["", "## Dermoscopy photos: MILK10k test half, never seen by the classifier", "", f"- AUROC, cancer against benign lesion: {au(m['cancer_vs_benign'])}",
          f"- Cancers caught: {pc(m['cancers_caught'])}", f"- False alarms, benign lesions: {pc(m['false_alarms'])}",
          f"- False alarms, latest photo of 500 ordinary followed-up lesions: {pc(m['ordinary_moles_false_alarms'])}", "", "| Diagnosis | \"See a dermatologist soon\" |", "|---|---|"]
    L += [f"| {k} | {pc(v)} |" for k, v in m["by_diagnosis"].items()]
    L += ["", "## Pictures that are not skin: 500 COCO photos without people", "", "| Sent as | \"Not a skin photo\" | All answers |", "|---|---|---|"]
    L += [f"| {k} | {pc(v['refused'])} | {json.dumps(v['answers'])} |" for k, v in r["not_skin_coco"].items()]
    L += ["", "DDI: Stanford University School of Medicine Dataset Research Use Agreement (accepted 24 Dec 2026). Totals and groups only; nothing per image is stored.", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    say("\n".join(L))


if __name__ == "__main__":
    {"pick": pick, "embed": embed, "fit": fit, "score": score, "rehearse": lambda: score(True)}[sys.argv[1]]()
