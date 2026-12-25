"""WP8: predict from the baseline CT outlines whether total tumour volume shrinks. Rules: training/wp8/PROTOCOL.md.

  python training/wp8/wp8.py fit     # cross-validation on the training patients, freezes training/wp8/frozen.json
  python training/wp8/wp8.py test    # scores the held-out patients once
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA, FROZEN, RESULTS = Path("D:/datasets/longct_hf"), HERE / "frozen.json", HERE.parents[1] / "results" / "wp8_2026-12-25"
CORRUPTED = "01161aaa0b 0e51011a4c 65cfedc125 7ef605fc8d 8d3bba7425 e165421110 ebf11048b1".split()
SITES = {"liver": "Liver", "lung": "Lung", "lymph_node": "Lymph node", "soft_tissue": "Soft tissue / Skin"}
INPUTS = ["log_total_volume", "log_lesions", "log_largest_volume", "sites", *SITES, "other_site"]
SHRINKS, STRICT = 0.70, 0.343  # follow-up / baseline volume; 0.343 = 0.7 ** 3


def outside(position, slices):
    """True if a propagated position is known and lies outside the scan."""
    if not isinstance(position, str) or slices is None:
        return False
    x, y, z = map(float, position.split())
    return bool(not (0 <= x < 512 and 0 <= y < 512 and 0 <= z <= slices - 1))


def load():
    table = pd.read_csv(DATA / "meta" / "lesions_metadata.csv")
    measured = pd.read_csv(DATA / "lesions.csv")
    slices = pd.read_csv(DATA / "images.csv").set_index(["patient_id", "when", "image"]).slices.to_dict()
    table, measured = (t[~t.patient_id.isin(CORRUPTED)].copy() for t in (table, measured))
    table["skip"] = [
        (r.topology_class == "DISAPPEARING" and outside(r.cog_propagated, slices.get((r.patient_id, "FU", r.img_id_fu))))
        or (r.topology_class == "NEWLYAPPEARING" and outside(r.cog_backpropagated, slices.get((r.patient_id, "BL", r.img_id_bl))))
        for r in table.itertuples()]
    table["blank"] = (table.topology_class == "DISAPPEARING") & table.volume_fu.isna()
    m = measured.merge(table[["patient_id", "lesion_id", "lesion_type", "skip", "blank"]], on=["patient_id", "lesion_id"], how="left", validate="many_to_one")
    assert m["skip"].notna().all()
    m["skip"], m["blank"] = m["skip"].astype(bool), m["blank"].astype(bool)
    base = m[m.when == "BL"]
    out = {}
    for pid, b in base.groupby("patient_id"):
        types = set(b.lesion_type)
        out[pid] = dict(log_total_volume=np.log(b.volume.sum()), log_lesions=np.log(len(b)), log_largest_volume=np.log(b.volume.max()), sites=len(types),
                        **{k: int(v in types) for k, v in SITES.items()}, other_site=int(bool(types - set(SITES.values()))))
    d = pd.DataFrame(out).T

    def ratio(rows):
        t = rows.pivot_table(index="patient_id", columns="when", values="volume", aggfunc="sum").reindex(columns=["BL", "FU"])
        return (t.FU.fillna(0) / t.BL).reindex(d.index)  # NaN without a baseline lesion
    d["ratio"], d["ratio_all"], d["ratio_no_blank"] = ratio(m[~m["skip"]]), ratio(m), ratio(m[~m["skip"] & ~m.blank])
    counts = dict(patients=len(d), without_outcome=int(d.ratio.isna().sum()), baseline_lesions=len(base), followup_lesions=int((m.when == "FU").sum()),
                  not_assessable_gone=int((table["skip"] & (table.topology_class == "DISAPPEARING")).sum()),
                  not_assessable_new=int((table["skip"] & (table.topology_class == "NEWLYAPPEARING")).sum()), blank_followup_volume=int(table.blank.sum()),
                  site_unclear=int((base.lesion_type == "unclear").sum()), missing_inputs=int(d[INPUTS].isna().sum().sum()))
    d = d[d.ratio.notna()].sort_index()
    d["y"] = (d.ratio <= SHRINKS).astype(int)
    train, test = train_test_split(d.index.to_numpy(), test_size=0.30, random_state=0, stratify=d.y)
    return d.loc[np.sort(train)], d.loc[np.sort(test)], counts


def candidates():
    out = {f"logistic C={c}": (lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))) for c in (0.01, 0.1, 1, 10)}
    for depth in (1, 2):
        for rounds in (50, 100):
            out[f"boosting depth={depth} rounds={rounds}"] = lambda depth=depth, rounds=rounds: HistGradientBoostingClassifier(
                max_depth=depth, max_iter=rounds, learning_rate=0.05, min_samples_leaf=20, early_stopping=False, random_state=0)
    return out


def cv(make, x, y):
    scores = []
    for seed in range(10):
        p = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            p[b] = make().fit(x[a], y[a]).predict_proba(x[b])[:, 1]
        scores.append(roc_auc_score(y, p))
    return float(np.mean(scores)), float(np.std(scores))


def one_input():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000))


def digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def weights(pipe):
    s, m = pipe[0], pipe[1]
    return dict(mean=s.mean_.tolist(), scale=s.scale_.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


def fit():
    train, test, counts = load()
    x, y = train[INPUTS].to_numpy(float), train.y.to_numpy()
    print(json.dumps(counts), f"\ntraining {len(train)} patients, {y.sum()} shrink | held out {len(test)} patients, {int(test.y.sum())} shrink (only counted)")
    scores = {}
    for name, make in candidates().items():
        scores[name] = cv(make, x, y)
        print(f"  {name:32} AUROC {scores[name][0]:.3f} (sd over repeats {scores[name][1]:.3f})", flush=True)
    base = cv(one_input, x[:, :1], y)
    print(f"  {'one input: total volume':32} AUROC {base[0]:.3f}")
    linear, boost = (max((k for k in scores if k.startswith(w)), key=lambda k: scores[k][0]) for w in ("logistic", "boosting"))
    chosen = boost if scores[boost][0] > scores[linear][0] + 0.01 else linear
    model, baseline = candidates()[chosen]().fit(x, y), one_input().fit(x[:, :1], y)
    import sklearn
    FROZEN.write_text(json.dumps(dict(
        chosen=chosen, inputs=INPUTS, shrinks_at_ratio=SHRINKS, counts=counts, training=dict(patients=len(train), shrink=int(y.sum()), ids_sha256=digest(train.index)),
        held_out=dict(patients=len(test), shrink=int(test.y.sum()), ids_sha256=digest(test.index)), cross_validation={k: dict(auroc=v[0], sd=v[1]) for k, v in scores.items()},
        baseline_cross_validation=base[0], model=weights(model) if chosen.startswith("logistic") else None, baseline=weights(baseline),
        training_scores_sha256=hashlib.sha256(np.round(model.predict_proba(x)[:, 1], 9).tobytes()).hexdigest(), sklearn=sklearn.__version__,
        data_sha256=hashlib.sha256((DATA / "sha256.json").read_bytes()).hexdigest()), indent=1), encoding="utf-8")
    print("chosen:", chosen)


def test():
    if (RESULTS / "results.json").exists():
        raise SystemExit("The held-out patients were already scored.")
    if subprocess.run(["git", "status", "--porcelain", "--", str(HERE)], capture_output=True, text=True, cwd=HERE).stdout.strip():
        raise SystemExit("Commit training/wp8 first.")
    f = json.loads(FROZEN.read_text(encoding="utf-8"))
    train, held, counts = load()
    assert digest(train.index) == f["training"]["ids_sha256"] and digest(held.index) == f["held_out"]["ids_sha256"]
    x, y = train[INPUTS].to_numpy(float), train.y.to_numpy()
    model, baseline = candidates()[f["chosen"]]().fit(x, y), one_input().fit(x[:, :1], y)
    assert hashlib.sha256(np.round(model.predict_proba(x)[:, 1], 9).tobytes()).hexdigest() == f["training_scores_sha256"], "not the frozen model"
    xt = held[INPUTS].to_numpy(float)
    p, q = model.predict_proba(xt)[:, 1], baseline.predict_proba(xt[:, :1])[:, 1]

    def compare(yt, keep):
        yt, a, b = yt[keep], p[keep], q[keep]
        rng, boot = np.random.default_rng(0), []
        while len(boot) < 2000:
            i = rng.integers(0, len(yt), len(yt))
            if 0 < yt[i].sum() < len(i):
                boot.append((roc_auc_score(yt[i], a[i]), roc_auc_score(yt[i], b[i])))
        boot = np.array(boot)
        ci = lambda v: [round(float(k), 4) for k in np.percentile(v, [2.5, 97.5])]  # noqa: E731
        u, v = roc_auc_score(yt, a), roc_auc_score(yt, b)
        return dict(patients=len(yt), shrink=int(yt.sum()), model=dict(auroc=round(u, 4), ci=ci(boot[:, 0]), auprc=round(average_precision_score(yt, a), 4), brier=round(brier_score_loss(yt, a), 4)),
                    baseline=dict(auroc=round(v, 4), ci=ci(boot[:, 1]), auprc=round(average_precision_score(yt, b), 4), brier=round(brier_score_loss(yt, b), 4)),
                    difference=dict(auroc=round(u - v, 4), ci=ci(boot[:, 0] - boot[:, 1])))
    everyone = np.ones(len(held), bool)
    r = dict(primary=compare(held.y.to_numpy(), everyone), strict_65_7_percent=compare((held.ratio <= STRICT).astype(int).to_numpy(), everyone),
             all_lesions_counted=compare((held.ratio_all <= SHRINKS).astype(int).to_numpy(), held.ratio_all.notna().to_numpy()),
             without_blank_lesions=compare((held.ratio_no_blank <= SHRINKS).astype(int).to_numpy(), held.ratio_no_blank.notna().to_numpy()), brier_of_always_the_training_share=round(brier_score_loss(held.y, np.full(len(held), y.mean())), 4))
    r["better_than_chance"], r["better_than_baseline"] = r["primary"]["model"]["ci"][0] > 0.5, r["primary"]["difference"]["ci"][0] > 0
    r["counts"], r["chosen"], r["commit"] = counts, f["chosen"], subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    held.assign(model=p, one_input=q).to_csv(DATA / "test_scores.csv")  # per patient: stays out of git
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
