"""WP5 rejector (training/wp5/PROTOCOL_rejector.md). Steps, in order:

    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\rejector.py pick            # sample both halves (names only)
    backend\\.venv\\Scripts\\python.exe training\\wp5\\rejector.py embed train   # classifier embeddings, development half
    D:\\ml-venv\\Scripts\\python.exe training\\wp5\\rejector.py fit             # logistic regression, cut-off, freeze
    backend\\.venv\\Scripts\\python.exe training\\wp5\\rejector.py score         # test half, ONCE (commit the freeze first)
"""
import csv
import hashlib
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check as c  # noqa: E402  (sets one thread per process; start(), read(), upload(), single())

WORK, OUT = c.WORK, c.REPO / "results" / "wp5_2026-12-24"
SAMPLE, MODEL, FROZEN = WORK / "rejector_sample.csv", WORK / "rejector.json", HERE / "frozen_rejector.json"
RESULTS = OUT / "rejector_test.json"
CS, MAX_DERM_REJECTED, PROCS = (0.001, 0.01, 0.1, 1.0), 0.01, 4


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(c.REPO / "training" / "data" / "logs" / "wp5_rejector.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ sample (ml-venv: pandas)
def pick():
    import pandas as pd

    man = pd.read_csv(WORK / "manifest.csv", dtype=str)
    rng = np.random.default_rng(0)
    out = []
    for half, role, n_scin, n_each in (("dev", "train", 2000, 1000), ("test", "test", 500, 250)):
        d = man[man.half == half]
        s = d[d["set"] == "scin"].sort_values(["case", "index"])
        groups = {k: g for k, g in s.groupby("case")}
        cases = rng.choice(np.array(sorted(groups)), n_scin, replace=False)
        out.append(pd.concat([groups[k].iloc[[rng.integers(len(groups[k]))]] for k in cases]).assign(role=role))
        for name in ("serial", "milk"):
            x = d[d["set"] == name].sort_values("name")
            out.append(x.iloc[np.sort(rng.choice(len(x), n_each, replace=False))].assign(role=role))
    sm = pd.concat(out, ignore_index=True)
    assert not set(sm[sm.role == "train"].unit) & set(sm[sm.role == "test"].unit), "a unit is in both halves"
    sm.to_csv(SAMPLE, index=False)
    say("sample: " + str(sm.groupby(["role", "set"]).size().to_dict()))


def rows(role):
    with open(SAMPLE, newline="", encoding="utf-8") as f:
        r = [x for x in csv.DictReader(f) if x["role"] == role]
    assert all(x["half"] == {"train": "dev", "test": "test"}[role] for x in r)
    return r


# ------------------------------------------------------------------ embeddings (backend venv)
def embed_one(row):
    data, _ = c.upload(c.read(row["path"]))
    emb = c.web["adapter"].vision.encode(c.web["decode"](data), 8)[1].mean(0)
    return row["set"], row["name"], row["case"], row["unit"], emb.astype(np.float32)


def embed(role, todo, parts=None):
    """Embeddings in the order of `todo`. With `parts`, every 200 are saved there and a restarted run skips them."""
    done = {}
    if parts:
        parts.mkdir(parents=True, exist_ok=True)
        for f in sorted(parts.glob("part_*.npz")):
            z = np.load(f)
            done.update({(a, b, k): (a, b, k, u, e) for a, b, k, u, e in zip(z["set"], z["name"], z["case"], z["unit"], z["emb"])})
    left_over = [r for r in todo if (r["set"], r["name"], r["case"]) not in done]
    if done:
        say(f"embeddings ({role}): {len(done):,} saved earlier, {len(left_over):,} to go")
    got, t0, last, batch = [], time.time(), 0.0, []
    with Pool(PROCS, initializer=c.start, maxtasksperchild=500) as pool:
        for r in pool.imap(embed_one, left_over, chunksize=4):
            got.append(r)
            batch.append(r)
            if parts and (len(batch) >= 200 or len(got) == len(left_over)):
                n = len(list(parts.glob("part_*.npz")))
                np.savez(parts / f"part_{n:03d}.npz", set=[g[0] for g in batch], name=[g[1] for g in batch],
                         case=[g[2] for g in batch], unit=[g[3] for g in batch], emb=np.stack([g[4] for g in batch]))
                batch = []
            if time.time() - last >= 10 or len(got) == len(left_over):
                left = (time.time() - t0) / len(got) * (len(left_over) - len(got))
                say(f"embeddings ({role}): {len(done) + len(got):,}/{len(todo):,} | time left {int(left // 60)}m {int(left % 60):02d}s")
                last = time.time()
    done.update({(g[0], g[1], g[2]): g for g in got})
    return [done[(r["set"], r["name"], r["case"])] for r in todo]


def embed_train():
    out = WORK / "rejector_train.npz"
    if out.exists():
        say("training embeddings already saved")
        return
    got = embed("train", rows("train"), parts=WORK / "rejector_parts")
    np.savez(out, set=[g[0] for g in got], name=[g[1] for g in got], unit=[g[3] for g in got], emb=np.stack([g[4] for g in got]))


# ------------------------------------------------------------------ fit and freeze (ml-venv: scikit-learn)
def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    assert not FROZEN.exists(), "already frozen"
    z = np.load(WORK / "rejector_train.npz")
    X, y, g, s = z["emb"].astype(float), (z["set"] == "scin").astype(int), z["unit"], z["set"]
    make = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=20000))  # noqa: E731
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    oof, auc = {}, {}
    for C in CS:
        o = np.zeros(len(y))
        for trn, val in folds:
            o[val] = make(C).fit(X[trn], y[trn]).predict_proba(X[val])[:, 1]
        oof[C], auc[C] = o, float(roc_auc_score(y, o))
        say(f"fit: C={C} | cross-validation AUROC {auc[C]:.4f}")
    C = min(C for C in CS if auc[C] >= max(auc.values()) - 0.001)
    o = oof[C]
    cut = float(np.quantile(o[y == 0], 1 - MAX_DERM_REJECTED, method="higher"))
    rej = {k: float((o[s == k] > cut).mean()) for k in ("scin", "serial", "milk")}
    m = make(C).fit(X, y)
    sc, lr = m.steps[0][1], m.steps[1][1]
    MODEL.write_text(json.dumps(dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(),
                                     intercept=float(lr.intercept_[0]))), encoding="utf-8")
    frozen = dict(model="logistic regression on the v2 classifier embedding (8 views)", C=C, cutoff=cut,
                  rule="reject when score > cut-off; cut-off = 99th percentile (higher) of out-of-fold dermoscopy scores",
                  cv_auroc={str(k): v for k, v in auc.items()}, oof_rejected=rej,
                  training_images={k: int((s == k).sum()) for k in ("scin", "serial", "milk")},
                  model_file="training/data/wp5/rejector.json (git-ignored)", model_sha256=sha(MODEL))
    FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    say(f"frozen: C={C}, cut-off {cut:.6f}, out-of-fold rejected: " + ", ".join(f"{k} {v:.1%}" for k, v in rej.items()))


# ------------------------------------------------------------------ score the test half once (backend venv)
def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(mid - half, 0)), float(min(mid + half, 1))]


def share(mask, units):
    mask = np.asarray(mask, bool)
    k, n = int(mask.sum()), len(mask)
    if k in (0, n):
        return dict(count=k, of=n, share=k / n, ci=wilson(k, n), interval="Wilson")
    _, inv = np.unique(units, return_inverse=True)
    s, cnt = np.bincount(inv, mask.astype(float)), np.bincount(inv).astype(float)
    p = np.random.default_rng(0).integers(0, len(s), (2000, len(s)))
    ci = [float(v) for v in np.quantile(s[p].sum(1) / cnt[p].sum(1), [0.025, 0.975])]
    return dict(count=k, of=n, share=k / n, ci=ci, interval="cluster bootstrap")


def score():
    if RESULTS.exists():
        raise SystemExit("the test half has already been scored; it is not scored again")
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert sha(MODEL) == fz["model_sha256"], "model file differs from the frozen checksum"
    clean = subprocess.run(["git", "-C", str(c.REPO), "status", "--porcelain", "--", str(FROZEN)], capture_output=True, text=True)
    assert not clean.stdout.strip(), "commit frozen_rejector.json before scoring"
    m = json.loads(MODEL.read_text(encoding="utf-8"))
    test = rows("test")
    got = embed("test", test)
    E = np.stack([g[4] for g in got]).astype(float)
    z = (E - np.array(m["mean"])) / np.array(m["scale"])
    p = 1 / (1 + np.exp(-(z @ np.array(m["coef"]) + m["intercept"])))
    rejected = p > fz["cutoff"]
    s = np.array([g[0] for g in got])
    unit = np.array([g[3] for g in got])
    res = dict(frozen_sha256=fz["model_sha256"], cutoff=fz["cutoff"],
               rejected={k: share(rejected[s == k], unit[s == k]) for k in ("scin", "serial", "milk")})
    res["rejected"]["dermoscopy_all"] = share(rejected[s != "scin"], unit[s != "scin"])
    y = (s == "scin").astype(int)
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    res["auroc_scin_vs_dermoscopy"] = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))

    through = [r for r, rj, k in zip(test, rejected, s) if k == "scin" and not rj]
    say(f"rejector: {int(rejected[s == 'scin'].sum())} of {int(y.sum())} SCIN rejected; running every other check on the {len(through)} that got through")
    others, t0 = [], time.time()
    if through:
        with Pool(PROCS, initializer=c.start) as pool:
            for r in pool.imap(c.single, through):
                others.append((r[0]["reasons"], r[0]["unfamiliar"]))
                if len(others) % 10 == 0 or len(others) == len(through):
                    say(f"other checks: {len(others)}/{len(through)}")
    passed = sum(not reasons for reasons, _ in others)
    reasons = {}
    for rs, _ in others:
        for x in rs:
            reasons[x] = reasons.get(x, 0) + 1
    res["scin_that_got_through"] = dict(count=len(through), pass_every_other_check=passed, of_all_scin=int(y.sum()), reasons=reasons)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1), encoding="utf-8")
    pc = lambda x: f"{x['share']:.1%} ({x['ci'][0]:.1%}-{x['ci'][1]:.1%}; {x['count']}/{x['of']})"  # noqa: E731
    t = res["scin_that_got_through"]
    L = ["# WP5 rejector: test half, scored once", "",
         "Protocol: `training/wp5/PROTOCOL_rejector.md`. Frozen before scoring: `training/wp5/frozen_rejector.json` "
         f"(C = {fz['C']}, cut-off {fz['cutoff']:.6f}, training out-of-fold rejected: "
         + ", ".join(f"{k} {v:.1%}" for k, v in fz["oof_rejected"].items()) + ").", "",
         "| Test images | Rejected | 95 % interval |", "|---|---|---|"]
    names = dict(scin="SCIN phone photos (should reject)", serial="ISIC serial dermoscopy (should accept)",
                 milk="MILK10k dermoscopy (should accept)", dermoscopy_all="All dermoscopy")
    for k, n in names.items():
        x = res["rejected"][k]
        L.append(f"| {n} | {x['share']:.1%} ({x['count']}/{x['of']}) | {x['ci'][0]:.1%}-{x['ci'][1]:.1%} |")
    L += ["", f"AUROC of the score, SCIN against dermoscopy: {res['auroc_scin_vs_dermoscopy']:.4f}.", "",
          f"SCIN photos that got through: {t['count']} of {t['of_all_scin']}. Of these, **{t['pass_every_other_check']} pass every other "
          f"image check** (unfamiliar-image distance, blur or glare, lesion found, outline confidence). Reasons on the others: "
          f"{json.dumps(t['reasons'])}.", "",
          "The website, the classifier and every existing threshold are unchanged. No image is committed.", ""]
    (OUT / "rejector_test.md").write_text("\n".join(L), encoding="utf-8")
    for line in L[3:]:
        say(line)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "pick":
        pick()
    elif step == "embed":
        embed_train()
    elif step == "fit":
        fit()
    else:
        score()
