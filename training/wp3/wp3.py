"""WP3 (training/wp3/PROTOCOL.md): SLICE-3D 3D-TBP measurements. Model A (measurements + age, sex, site) and
Model B (+ image classifier), patient-grouped CV on the training patients, SHAP for Model A, results by site.

Held-out patients are never read beyond counting them. Steps are resumable: the download resumes, and classifier
features are saved in chunks. Run from the repository root with D:\\ml-venv\\Scripts\\python.exe.
"""
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
MAIN = Path(os.environ.get("MT_MAIN", "D:/MAJOR__PROJECT_WEB_DEV"))   # the v2 model files live in the main checkout
sys.path.insert(0, str(REPO / "training" / "v3"))
sys.path.insert(0, str(REPO / "training" / "wp2"))
sys.path.insert(0, str(REPO / "training" / "wp3"))
import train as v3  # noqa: E402  (make() for the logistic pipeline)
import treeshap as ts  # noqa: E402
from common import Log, eta  # noqa: E402
from export import export  # noqa: E402
from features import folds  # noqa: E402
from fetch import fetch  # noqa: E402

sys.path.insert(0, str(MAIN / "ml_service"))
from app.longitudinal import tabular  # noqa: E402

BASE = "https://isic-archive.s3.amazonaws.com/challenges/2024"
FILES = ["ISIC_2024_Training_GroundTruth.csv", "ISIC_2024_Training_Supplement.csv", "ISIC_2024_Training_Input.zip"]
DATA = REPO / "training" / "data" / "wp3"
OUT = REPO / "results" / "wp3_2026-12-24"
MODEL_DIR = MAIN / "ml_service" / "models" / "melanotrack-longitudinal" / "v2"
K, TIE, N_BENIGN_B, N_BENIGN_SHAP, N_BOOT, PROCS = 5, 0.005, 30000, 5000, 2000, 6
LEAK = re.compile(r"iddx|mel_|lesion_id|target|malignant|attribution|license", re.I)
EXCLUDE_TBP = {"tbp_lv_dnn_lesion_confidence", "tbp_lv_nevi_confidence", "tbp_lv_location", "tbp_lv_location_simple"}
GRID = [("logistic", dict(C=c)) for c in (0.01, 0.1, 1.0)] + \
       [("boosting", dict(max_depth=d, max_iter=it)) for d in (3, 6) for it in (200, 500)]


def make(family, s, seed=0):
    if family == "logistic":
        return v3.make("logistic", s)
    return HistGradientBoostingClassifier(learning_rate=0.05, min_samples_leaf=50, l2_regularization=1.0, **s,
                                          class_weight="balanced", early_stopping=False, random_state=seed)


def auroc(y, s):
    from scipy.stats import rankdata
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return np.nan
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pauc80(y, s):
    """ISIC 2024 metric: partial AUC above 80 % true-positive rate (range 0-0.2)."""
    max_fpr = 0.2
    v = roc_auc_score(np.abs(y - 1), -s, max_fpr=max_fpr)
    return float(0.5 * max_fpr ** 2 + (max_fpr - 0.5 * max_fpr ** 2) / (1.0 - 0.5) * (v - 0.5))


def boot(groups, seed=0, n=N_BOOT):
    pats = np.unique(groups)
    rows = {p: np.flatnonzero(groups == p) for p in pats}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[p] for p in rng.choice(pats, len(pats))]) for _ in range(n)]


# ------------------------------------------------------------------------------------------ data
def load(log):
    for f in FILES:
        fetch(f"{BASE}/{f}", DATA / f, log)
    gt = pd.read_csv(DATA / FILES[0])
    sup = pd.read_csv(DATA / FILES[1], low_memory=False)
    with zipfile.ZipFile(DATA / FILES[2]) as z:
        inner = {Path(n).name: n for n in z.namelist()}
        meta = pd.read_csv(z.open(inner["metadata.csv"]), low_memory=False)
        texts = {k: z.read(inner[k]).decode("utf-8", errors="replace") for k in ("LICENSE.txt", "ATTRIBUTION.txt") if k in inner}
    (OUT / "slice3d_LICENSE.txt").write_text(texts.get("LICENSE.txt", ""), encoding="utf-8")
    (OUT / "slice3d_ATTRIBUTION.txt").write_text(texts.get("ATTRIBUTION.txt", ""), encoding="utf-8")
    meta = meta.merge(sup[["isic_id"] + [c for c in sup.columns if c not in meta.columns]], on="isic_id", how="left", validate="one_to_one")
    tcol = next(c for c in ("malignant", "target") if c in gt.columns)
    d = meta.merge(gt[["isic_id", tcol]].rename(columns={tcol: "y"}), on="isic_id", how="inner", validate="one_to_one")
    d["y"] = d.y.astype(int)
    d["melanoma"] = (d.y == 1) & d.get("iddx_full", pd.Series("", index=d.index)).fillna("").str.contains("Melanoma")
    return d


def split(d):
    pat = d.groupby("patient_id").y.max().rename("mal").to_frame()
    pat["h"] = [hashlib.md5(f"wp3:{p}".encode()).hexdigest() for p in pat.index]
    held = set()
    for _, g in pat.groupby("mal"):
        g = g.sort_values("h")
        held |= set(g.index[4::5])
    return d.assign(held_out=d.patient_id.isin(held))


def features(d):
    tbp = [c for c in d.columns if c.startswith("tbp_lv_") and c not in EXCLUDE_TBP and pd.api.types.is_numeric_dtype(d[c])]
    X = d[tbp].astype(float).copy()
    if "clin_size_long_diam_mm" in d:
        X["clin_size_long_diam_mm"] = pd.to_numeric(d.clin_size_long_diam_mm, errors="coerce")
    X["age"] = pd.to_numeric(d.age_approx, errors="coerce")
    X["sex_male"] = d.sex.map({"male": 1.0, "female": 0.0})
    site = d.anatom_site_general
    for s in sorted(site.dropna().unique()):
        X[f"site_{re.sub(r'[^a-z]+', '_', s.lower()).strip('_')}"] = (site == s).astype(float)
    X["site_missing"] = site.isna().astype(float)
    if "tbp_tile_type" in d:
        X["tile_xp"] = d.tbp_tile_type.astype(str).str.contains("XP", case=False).astype(float)
    bad = [c for c in X.columns if LEAK.search(c)]
    assert not bad, f"leaking columns selected: {bad}"
    return X


# ------------------------------------------------------------------------------------------ classifier features
_Z, _V, _NAMES = None, None, None


def _init(zip_path, names):
    global _Z, _V, _NAMES
    import cv2
    cv2.setNumThreads(1)
    from app.longitudinal.vision import Vision
    _Z, _V, _NAMES = zipfile.ZipFile(zip_path), Vision(MODEL_DIR, threads=1), names


def _classify(iid):
    from PIL import Image
    from app.longitudinal.vision import SEQ_VIEWS
    try:
        rgb = np.asarray(Image.open(io.BytesIO(_Z.read(_NAMES[iid]))).convert("RGB"))
        logits, emb, _ = _V.encode(rgb, SEQ_VIEWS)
        p = _V.melanoma_probability(logits.mean(0))
        return dict(isic_id=iid, p_mel=p, ood=_V.ood_distance(emb.mean(0)), error="")
    except Exception as e:  # noqa: BLE001
        return dict(isic_id=iid, p_mel=np.nan, ood=np.nan, error=repr(e))


def classifier_features(ids, log, state):
    parts = DATA / "clf_parts"
    parts.mkdir(parents=True, exist_ok=True)
    zpath = DATA / FILES[2]
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    missing = [i for i in ids if i not in names]
    if missing:
        log(f"classifier: {len(missing)} images not in the zip (first: {missing[:3]})")
    ids = [i for i in ids if i in names]
    chunks = [ids[i:i + 1000] for i in range(0, len(ids), 1000)]
    t0, done = time.time(), 0
    todo = [(k, c) for k, c in enumerate(chunks) if not (parts / f"chunk_{k:04d}.csv").exists()]
    done = (len(chunks) - len(todo)) * 1000
    log(f"classifier: {len(ids):,} images in {len(chunks)} chunks; {len(todo)} chunks to run with {PROCS} processes")
    with Pool(PROCS, initializer=_init, initargs=(str(zpath), names), maxtasksperchild=2000) as pool:
        for k, c in todo:
            rows = []
            for r in pool.imap_unordered(_classify, c, chunksize=16):
                rows.append(r)
                done += 1
                if done % 200 == 0:
                    state["line"] = f"classifier: images {done:,}/{len(ids):,} | time left {eta(done - (len(chunks) - len(todo)) * 1000, len(todo) * 1000, t0)}"
            pd.DataFrame(rows).to_csv(parts / f"chunk_{k:04d}.csv", index=False)
    return pd.concat([pd.read_csv(p) for p in sorted(parts.glob("chunk_*.csv"))]).drop_duplicates("isic_id")


# ------------------------------------------------------------------------------------------ CV
def oof_scores(family, s, X, y, fold, state, line):
    o = np.zeros(len(y))
    for k in range(K):
        state["line"] = f"{line} | fold {k + 1}/{K}"
        trn, val = fold != k, fold == k
        o[val] = make(family, s).fit(X[trn], y[trn]).predict_proba(X[val])[:, 1]
    return o


def main():
    log = Log("wp3")
    state = dict(line="starting")
    stop = threading.Event()
    threading.Thread(target=lambda: [log(state["line"]) for _ in iter(lambda: stop.wait(10), True)], daemon=True).start()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    res = dict(protocol="training/wp3/PROTOCOL.md")
    log.header("WP3 STEP 1: DOWNLOAD (official ISIC archive) AND SPLIT BY PATIENT")
    OUT.mkdir(parents=True, exist_ok=True)
    d = split(load(log))
    log(f"metadata columns: {', '.join(d.columns)}")
    res["data"] = dict(lesions=len(d), patients=int(d.patient_id.nunique()), malignant=int(d.y.sum()), melanoma=int(d.melanoma.sum()),
                       held_out=dict(patients=int(d[d.held_out].patient_id.nunique()), lesions=int(d.held_out.sum()), malignant=int(d[d.held_out].y.sum())),
                       training=dict(patients=int(d[~d.held_out].patient_id.nunique()), lesions=int((~d.held_out).sum()), malignant=int(d[~d.held_out].y.sum()),
                                     melanoma=int(d[~d.held_out].melanoma.sum())),
                       licences=d.copyright_license.value_counts().to_dict() if "copyright_license" in d else {},
                       attributions=d.attribution.value_counts().to_dict() if "attribution" in d else {})
    log(f"{len(d):,} lesions, {d.patient_id.nunique()} patients, {int(d.y.sum())} malignant ({int(d.melanoma.sum())} melanoma); "
        f"held out {res['data']['held_out']['patients']} patients (not read further)")
    tr = d[~d.held_out].reset_index(drop=True)
    del d
    Xdf = features(tr)
    cols = list(Xdf.columns)
    res["model_A_columns"] = cols
    X, y, g = Xdf.to_numpy(float), tr.y.to_numpy(int), tr.patient_id.astype(str).to_numpy()
    fold = folds(g, y, K, seed=0)
    log(f"Model A: {len(cols)} columns: {', '.join(cols)}")

    log.header("WP3 STEP 2: MODEL A CROSS-VALIDATION (training patients, 5 patient folds)")
    rows, oofs = [], {}
    for i, (family, s) in enumerate(GRID):
        o = oof_scores(family, s, X, y, fold, state, f"training: Model A | model {family} | setting {s} | {i + 1}/{len(GRID)}")
        oofs[(family, json.dumps(s))] = o
        rows.append(dict(family=family, setting=json.dumps(s), auroc=roc_auc_score(y, o), pauc80=pauc80(y, o),
                         auprc=average_precision_score(y, o)))
        log(f"training: Model A | model {family} | setting {s} | cross-validation AUROC {rows[-1]['auroc']:.4f} | pAUC80 {rows[-1]['pauc80']:.4f}")
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "cv_model_A.csv", index=False)
    top = cv.auroc.max()
    order = ["logistic", "boosting"]
    fam = next(f for f in order if cv[cv.family == f].auroc.max() >= top - TIE)
    best = cv[cv.family == fam].sort_values("auroc", ascending=False).iloc[0]
    family, setting = best.family, json.loads(best.setting)
    oA = oofs[(family, best.setting)]
    benign_or_mel = (y == 0) | tr.melanoma.to_numpy()
    res["model_A"] = dict(family=family, setting=setting, auroc=float(best.auroc), pauc80=float(best.pauc80), auprc=float(best.auprc),
                          melanoma_vs_benign_auroc=auroc(tr.melanoma.to_numpy(int)[benign_or_mel], oA[benign_or_mel]))
    log(f"CHOSEN Model A: {family} {setting}; AUROC {best.auroc:.4f}, pAUC80 {best.pauc80:.4f}, melanoma vs benign {res['model_A']['melanoma_vs_benign_auroc']:.4f}")

    by_site = {}
    site = tr.anatom_site_general.fillna("missing")
    for s_, idx in site.groupby(site).groups.items():
        idx = np.asarray(idx)
        m = int(y[idx].sum())
        by_site[s_] = dict(lesions=len(idx), malignant=m, auroc=auroc(y[idx], oA[idx]) if m >= 5 else None)
    res["model_A_by_site"] = by_site
    if "attribution" in tr:
        src = tr.attribution.fillna("unknown").to_numpy()
        S = pd.get_dummies(src).to_numpy(float)
        o = oof_scores("logistic", dict(C=1.0), S, y, fold, state, "shortcut: source alone")
        res["shortcut"] = dict(source_alone_auroc=auroc(y, o), model_A_by_source={
            s_: dict(lesions=int((src == s_).sum()), malignant=int(y[src == s_].sum()),
                     auroc=auroc(y[src == s_], oA[src == s_]) if y[src == s_].sum() >= 5 else None) for s_ in np.unique(src)})
        log(f"source alone AUROC {res['shortcut']['source_alone_auroc']:.4f}")

    log.header("WP3 STEP 3: MODEL B (Model A + image classifier) ON ALL MALIGNANT + 30,000 BENIGN")
    rng = np.random.default_rng(0)
    ben = np.flatnonzero(y == 0)
    sub = np.sort(np.concatenate([np.flatnonzero(y == 1), rng.choice(ben, min(N_BENIGN_B, len(ben)), replace=False)]))
    try:
        clf = classifier_features(list(tr.isic_id.iloc[sub]), log, state).set_index("isic_id")
        p = clf.p_mel.reindex(tr.isic_id.iloc[sub]).to_numpy(float)
        ood = clf.ood.reindex(tr.isic_id.iloc[sub]).to_numpy(float)
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        XA, XB = X[sub], np.hstack([X[sub], logit[:, None], ood[:, None]])
        ys, gs = y[sub], g[sub]
        fs = folds(gs, ys, K, seed=0)
        oa = oof_scores(family, setting, XA, ys, fs, state, "Model B comparison: Model A on the subset")
        ob = oof_scores(family, setting, XB, ys, fs, state, "Model B comparison: Model B on the subset")
        bs = boot(gs)
        diffs = [auroc(ys[i], ob[i]) - auroc(ys[i], oa[i]) for i in bs]
        ok = ~np.isnan(p)
        res["model_B"] = dict(subset=dict(lesions=int(len(sub)), malignant=int(ys.sum()), classifier_errors=int((~ok).sum())),
                              auroc_A=auroc(ys, oa), auroc_B=auroc(ys, ob), pauc80_A=pauc80(ys, oa), pauc80_B=pauc80(ys, ob),
                              difference_B_minus_A=dict(difference=auroc(ys, ob) - auroc(ys, oa),
                                                        ci=[float(v) for v in np.nanquantile(diffs, [0.025, 0.975])]),
                              classifier_alone_auroc=auroc(ys[ok], p[ok]), ood_median=float(np.nanmedian(ood)),
                              ood_share_above_v2_limit=float(np.nanmean(ood > float(np.load(MODEL_DIR / "classifier_ood.npz")["tau_ood"]))))
        mb = res["model_B"]
        log(f"Model B: A {mb['auroc_A']:.4f}, B {mb['auroc_B']:.4f}, B-A {mb['difference_B_minus_A']['difference']:+.4f} "
            f"({mb['difference_B_minus_A']['ci'][0]:+.4f} to {mb['difference_B_minus_A']['ci'][1]:+.4f}); classifier alone {mb['classifier_alone_auroc']:.4f}")
    except Exception as e:  # noqa: BLE001 - Model B failing must not lose Model A and SHAP
        res["model_B"] = dict(error=repr(e))
        log(f"Model B FAILED: {e!r}; going on to SHAP")

    log.header("WP3 STEP 4: SHAP FOR MODEL A (refitted on all training patients)")
    state["line"] = "SHAP: fitting Model A on all training patients"
    m = make(family, setting).fit(X, y)
    rng = np.random.default_rng(1)
    ex = np.sort(np.concatenate([np.flatnonzero(y == 1), rng.choice(ben, min(N_BENIGN_SHAP, len(ben)), replace=False)]))
    Xe = X[ex]
    dct = json.loads(json.dumps(export(m)))
    if family == "boosting":
        for t, (pred,) in zip(dct["trees"], m._predictors):
            t["cover"] = pred.nodes["count"].astype(float).tolist()
        phi = np.zeros((len(Xe), X.shape[1]))
        t0 = time.time()
        for i, t in enumerate(dct["trees"]):
            phi += ts.tree_shap(t, Xe, X.shape[1])
            state["line"] = f"SHAP: trees {i + 1}/{len(dct['trees'])} | {len(Xe):,} lesions | time left {eta(i + 1, len(dct['trees']), t0)}"
        base = float(dct["baseline"] + sum(ts.expected_value(t) for t in dct["trees"]))
        pr = tabular.member_proba(dct, Xe)
        target = np.log(pr / (1 - pr))
        picks = [t for t in dct["trees"] if len({f for f, l in zip(t["feature"], t["left"]) if l >= 0}) <= 14][:3]
        brute = max((float(np.abs(ts.tree_shap(t, Xe[s:s + 1], X.shape[1])[0] - ts.brute_force(t, Xe[s], X.shape[1])).max())
                     for t in picks for s in range(5)), default=None)
    else:
        imp, sc, lr = m.steps[0][1], m.steps[1][1], m.steps[2][1]
        Z = sc.transform(imp.transform(Xe))
        c = lr.coef_[0]
        ph = c * (Z - Z.mean(0))
        phi = ph[:, :X.shape[1]].copy()
        ind = imp.indicator_.features_ if imp.indicator_ is not None else []
        for j, f in enumerate(ind):
            phi[:, f] += ph[:, X.shape[1] + j]
        base = float(lr.intercept_[0] + c @ Z.mean(0))
        target = lr.decision_function(Z)
        brute = None
    local = float(np.abs(base + phi.sum(1) - target).max())
    log(f"SHAP: local accuracy {local:.2e}; brute force {brute if brute is None else f'{brute:.2e}'}")
    mean_abs = pd.Series(np.abs(phi).mean(0), index=cols).sort_values(ascending=False)
    res["shap"] = dict(family=family, scale="log-odds", lesions=int(len(ex)), malignant=int(y[ex].sum()), base_value=base,
                       local_accuracy_max_error=local, brute_force_max_error=brute, mean_abs_shap=mean_abs.round(6).to_dict(),
                       checks_passed=bool(local <= 1e-9 and (brute is None or brute <= 1e-12)))
    if res["shap"]["checks_passed"]:
        figures(phi, Xe, cols, mean_abs)
    else:
        log("SHAP checks FAILED: no figure drawn")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_md(res)
    stop.set()
    log.header("WP3 SUMMARY")
    log((OUT / "results.md").read_text(encoding="utf-8")[:3000])


def figures(phi, X, cols, mean_abs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    top = list(mean_abs.index[:15])
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    rng = np.random.default_rng(0)
    for row, f in enumerate(reversed(top)):
        j = cols.index(f)
        v, s = X[:, j], phi[:, j]
        ok = ~np.isnan(v)
        rank = np.full(len(v), np.nan)
        rank[ok] = (rankdata(v[ok]) - 1) / max(ok.sum() - 1, 1)
        jit = rng.uniform(-0.3, 0.3, len(v))
        ax.scatter(s[~ok], row + jit[~ok], s=3, c="#9AA09A", linewidths=0, alpha=0.6, rasterized=True)
        sc = ax.scatter(s[ok], row + jit[ok], s=3, c=rank[ok], cmap="cividis", vmin=0, vmax=1, linewidths=0, alpha=0.8, rasterized=True)
    ax.axvline(0, color="#1F2421", lw=0.6)
    ax.set_yticks(range(len(top)), list(reversed(top)))
    ax.set_xlabel("SHAP value (log-odds of malignancy)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Feature value (rank within feature; grey = missing)")
    cb.set_ticks([0, 1], labels=["low", "high"])
    for ext in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"shap_summary_model_A.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.5, 4.0))
    ax.barh(range(len(top)), mean_abs[top][::-1].to_numpy(), color="#0072B2", height=0.7)
    ax.set_yticks(range(len(top)), list(reversed(top)))
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    for ext in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"shap_mean_abs_model_A.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_md(r):
    d, a = r["data"], r["model_A"]
    L = ["# WP3 results: 3D-TBP lesion characteristics (SLICE-3D)", "",
         "Protocol: `training/wp3/PROTOCOL.md`. Cross-validation on training patients only; held-out patients were not read.", "",
         f"- Data: {d['lesions']:,} lesions, {d['patients']:,} patients, {d['malignant']} malignant ({d['melanoma']} melanoma).",
         f"- Training patients: {d['training']['patients']:,} ({d['training']['lesions']:,} lesions, {d['training']['malignant']} malignant, "
         f"{d['training']['melanoma']} melanoma). Held out: {d['held_out']['patients']:,} patients ({d['held_out']['lesions']:,} lesions).",
         f"- Licences: " + ", ".join(f"{k} {v:,}" for k, v in d["licences"].items()) + ".",
         f"- Attribution: " + "; ".join(f"{k} ({v:,})" for k, v in d["attributions"].items()) + ".", "",
         "## Model A (3D-TBP measurements, age, sex, body site)", "",
         f"- Chosen: {a['family']} {a['setting']}. Cross-validation AUROC {a['auroc']:.4f}, pAUC above 80 % TPR {a['pauc80']:.4f}, "
         f"AUPRC {a['auprc']:.4f}. Melanoma against benign: AUROC {a['melanoma_vs_benign_auroc']:.4f}.",
         f"- Columns ({len(r['model_A_columns'])}): " + ", ".join(f"`{c}`" for c in r["model_A_columns"]) + ".", "",
         "| Body site | Lesions | Malignant | AUROC |", "|---|---|---|---|"]
    for s, v in r["model_A_by_site"].items():
        au = "counts only" if v["auroc"] is None else format(v["auroc"], ".3f")
        L.append(f"| {s} | {v['lesions']:,} | {v['malignant']} | {au} |")
    if "shortcut" in r:
        L += ["", f"Shortcut check: source alone AUROC {r['shortcut']['source_alone_auroc']:.4f}.", "",
              "| Source | Lesions | Malignant | Model A AUROC |", "|---|---|---|---|"]
        for s, v in r["shortcut"]["model_A_by_source"].items():
            L.append(f"| {s} | {v['lesions']:,} | {v['malignant']} | {'counts only' if v['auroc'] is None else round(v['auroc'], 3)} |")
    b = r["model_B"]
    L += ["", "## Model B (Model A + image classifier)", ""]
    if "error" in b:
        L.append(f"- FAILED: {b['error']}")
    else:
        L += [f"- Subset: {b['subset']['lesions']:,} lesions ({b['subset']['malignant']} malignant); classifier errors {b['subset']['classifier_errors']}.",
              f"- AUROC: A {b['auroc_A']:.4f}, B {b['auroc_B']:.4f}; **B − A {b['difference_B_minus_A']['difference']:+.4f} "
              f"({b['difference_B_minus_A']['ci'][0]:+.4f} to {b['difference_B_minus_A']['ci'][1]:+.4f})**.",
              f"- pAUC80: A {b['pauc80_A']:.4f}, B {b['pauc80_B']:.4f}. Classifier probability alone: AUROC {b['classifier_alone_auroc']:.4f}.",
              f"- Median out-of-distribution distance {b['ood_median']:.2f}"
              + ("" if b["ood_share_above_v2_limit"] is None else f"; {b['ood_share_above_v2_limit']:.1%} of tiles are above v2's unfamiliar-image limit") + "."]
    s = r["shap"]
    L += ["", "## SHAP for Model A", "",
          f"- {s['lesions']:,} training lesions ({s['malignant']} malignant), in-sample; scale {s['scale']}; base value {s['base_value']:.4f}.",
          f"- Checks: local accuracy {s['local_accuracy_max_error']:.1e}; brute force {s['brute_force_max_error']}; passed: {s['checks_passed']}.", "",
          "Ten features with the largest mean |SHAP|:", ""]
    L += [f"{i + 1}. `{k}` {v:.4f}" for i, (k, v) in enumerate(list(s["mean_abs_shap"].items())[:10])]
    L += ["", "Limits: one cross-validation repeat; cross-validation is not a held-out evaluation; Model B applies a dermoscopy",
          "classifier to non-dermoscopic tiles.", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
