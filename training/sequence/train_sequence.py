"""Step 3c. Trains the sequence model on the simulated visits and exports it for the ml-service.

Week 6 design: visit tokens -> one-layer GRU-128 -> attention pooling -> risk; five members with different seeds;
focal loss (gamma 2) + 0.5 x change loss; early stopping on validation AUPRC; temperature scaling; split-conformal
set (alpha 0.1). Left out on purpose: the metadata query and the concept scores. Progression is simulated, so age,
sex and body site carry no real information about it here and the model would only learn the simulation's artefacts.

What the model predicts (project definition, Week 4 M8 and Week 9 'endpoint A'): the lesion 'progressed' = it is a
melanoma OR it shows suspicious change (uneven growth with colour change). Benign lesions that are stable or grow
slowly and evenly are the negatives. As in Week 9, 70 % of melanomas and 25 % of benign lesions progress.

Splits (by lesion/patient): train -> weights; val -> early stopping, temperature, thresholds t1/t2;
cal -> conformal quantile and the disagreement limit; test (the 430 ISIC 2017 images of Weeks 5-9) -> final scores.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import ML, MODEL_DIR, SEED, WORK
from app.longitudinal.decision import SequenceModel, gate
from app.longitudinal.tokens import EMB_PCA, FEATURES, TOKEN_DIM, raw_tokens

P_MEL, P_BEN = 0.7, 0.25  # share of melanomas / benign lesions that progress (Week 9 main scenario)
MEMBERS, HIDDEN, CLIP = 5, 128, 6.0
ALPHA = 0.1
MAX_T = 5


# ------------------------------------------------------------------ data
class Visits:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.emb, self.feats = z["emb"], z["feats"].astype(np.float64)
        self.df = pd.DataFrame({k: z[k] for k in z.files if k not in ("emb", "feats")})
        self.df["logit"] = np.log(np.clip(self.df.p_mel, 1e-5, 1 - 1e-5) / np.clip(1 - self.df.p_mel, 1e-5, 1))
        self.seq = {}
        for (i, v), g in self.df.groupby(["image_id", "version"], sort=False):
            self.seq[i, v] = g.sort_values("t").index.to_numpy()
        self.lesions = self.df.drop_duplicates("image_id")[["image_id", "source", "group", "split", "melanoma"]].reset_index(drop=True)

    def ids(self, split):
        return self.lesions[self.lesions.split == split]

    def draw(self, split, rng, whole=False):
        """One scenario: per lesion its version and which visits were made. Returns a list of sample dicts."""
        out = []
        les = self.ids(split)
        prog = rng.random(len(les)) < np.where(les.melanoma == 1, P_MEL, P_BEN)
        for row, pr in zip(les.itertuples(), prog):
            rows = self.seq[row.image_id, "prog" if pr else "calm"]
            n = len(rows) if whole else int(rng.integers(2, len(rows) + 1))
            pick = np.sort(rng.choice(len(rows), n, replace=False))
            rows = rows[pick]
            ok = self.df.measured.to_numpy()[rows]
            if ok.sum() < 2:
                continue  # in production: no lesion outlined -> referral, never a score
            out.append(dict(rows=rows[ok], image_id=row.image_id, melanoma=row.melanoma, source=row.source,
                            progress=int(pr), y=int(pr or row.melanoma), kind=self.df.kind.to_numpy()[rows[0]]))
        return out

    def tokens(self, samples, pca):
        months = self.df.month.to_numpy()
        logit = self.df.logit.to_numpy()
        return [raw_tokens(self.emb[s["rows"]], logit[s["rows"]], self.feats[s["rows"]],
                           months[s["rows"]] - months[s["rows"][0]], pca.mean_, pca.components_) for s in samples]


def pad(tokens, mean, std):
    x = np.zeros((len(tokens), MAX_T, TOKEN_DIM), np.float32)
    m = np.zeros((len(tokens), MAX_T), bool)
    for i, t in enumerate(tokens):
        x[i, :len(t)] = np.clip((t - mean) / std, -CLIP, CLIP)
        m[i, :len(t)] = True
    return torch.from_numpy(x), torch.from_numpy(m)


# ------------------------------------------------------------------ model
class Member(nn.Module):
    def __init__(self, drop=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(TOKEN_DIM, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.att = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1, bias=False))
        self.drop = nn.Dropout(drop)
        self.risk, self.change = nn.Linear(HIDDEN, 1), nn.Linear(HIDDEN, 1)

    def forward(self, x, mask=None):
        s, _ = self.gru(self.proj(x))
        a = self.att(s).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(~mask, -1e9)
        a = torch.softmax(a, dim=1)
        c = self.drop((a.unsqueeze(-1) * s).sum(1))
        return self.risk(c).squeeze(-1), self.change(c).squeeze(-1), a


def focal(logit, y, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    return (((1 - torch.exp(-bce)) ** gamma) * bce).mean()


def train_member(seed, data, pca, mean, std, val, epochs=80, patience=12):
    """A new scenario (which lesions progress, which visits were made) is drawn in every epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    net = Member()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    vx, vm, vy = val
    best, best_ap, bad = None, -1.0, 0
    for epoch in range(epochs):
        samples = data.draw("train", rng)
        x, m = pad(data.tokens(samples, pca), mean, std)
        # modality dropout 0.3 on the image embedding, so the model does not lean on it alone
        x[torch.rand(len(x)) < 0.3, :, :EMB_PCA] = 0
        y = torch.tensor([s["y"] for s in samples], dtype=torch.float32)
        c = torch.tensor([s["progress"] for s in samples], dtype=torch.float32)
        net.train()
        for idx in torch.randperm(len(x)).split(64):
            r, ch, _ = net(x[idx], m[idx])
            loss = focal(r, y[idx]) + 0.5 * F.binary_cross_entropy_with_logits(ch, c[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(vy, net(vx, vm)[0].numpy())
        if ap > best_ap + 1e-4:
            best_ap, bad, best = ap, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best)
    net.eval()
    print(f"  member {seed}: best validation AUPRC {best_ap:.4f} ({epoch + 1} epochs)")
    return net


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, tokens):
        out = [m(tokens) for m in self.members]
        return torch.stack([o[0] for o in out], 1), torch.stack([o[1] for o in out], 1), torch.stack([o[2] for o in out], 1)


# ------------------------------------------------------------------ statistics
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_temperature(member_logits, y):
    """One temperature for all members, minimising the log loss of the averaged probability."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(5), 200))
    loss = [-np.mean(np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1))) for t in grid
            for p in [sigmoid(member_logits / t).mean(1)]]
    return float(grid[int(np.argmin(loss))])


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def boot(y, *scores, n=2000):
    """95 % CI of each AUROC, and of the difference between the first two, resampling lesions."""
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n):
        k = rng.integers(0, len(y), len(y))
        if 0 < y[k].sum() < len(k):
            out.append([roc_auc_score(y[k], s[k]) for s in scores])
    out = np.array(out)
    ci = [tuple(np.percentile(out[:, i], [2.5, 97.5])) for i in range(out.shape[1])]
    diff = tuple(np.percentile(out[:, 0] - out[:, 1], [2.5, 97.5])) if out.shape[1] > 1 else None
    return ci, diff


def sens_at_spec(y, s, spec):
    thr = np.quantile(s[y == 0], spec)
    return float((s[y == 1] > thr).mean())


def change_table(data, samples):
    """Simple per-lesion change features for the logistic-regression baseline (first vs last visit, per month)."""
    size = [FEATURES.index(f) for f in ("area", "eq_diameter", "max_diameter", "perimeter")]
    rows = []
    for s in samples:
        f = data.feats[s["rows"]].copy()
        f[:, size] = np.log(np.maximum(f[:, size], 1e-6))
        months = data.df.month.to_numpy()[s["rows"]]
        d = f[-1] - f[0]
        rows.append(np.concatenate([d, d / max(months[-1] - months[0], 1)]))
    return np.array(rows)


def growth(data, samples):
    a = data.feats[:, FEATURES.index("area")]
    return np.array([a[s["rows"][-1]] / max(a[s["rows"][0]], 1) - 1 for s in samples])


def image_checks():
    """Quality limits from the real training photos: the blurriest 1 % and the 1 % with the most glare are flagged."""
    from PIL import Image

    from common import IMG
    from app.longitudinal.vision import quality, to_frame
    index = pd.read_csv(WORK / "index.csv")
    q = np.array([quality(to_frame(np.asarray(Image.open(IMG / f"{i}.jpg").convert("RGB")))[0])
                  for i in index.image_id[index.split != "test"]])
    return {"sharpness_min": float(np.percentile(q[:, 0], 1)), "sharpness_typical": float(np.median(q[:, 0])),
            "glare_max": float(max(0.02, np.percentile(q[:, 1], 99)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", default=str(WORK / "visits.npz"))
    ap.add_argument("--out", default=str(MODEL_DIR))
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()
    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.time()
    data = Visits(args.visits)
    print(data.lesions.groupby(["split", "source"]).melanoma.agg(["size", "sum"]).to_string())

    # input scaling, from training visits only
    train_rows = data.df.index[(data.df.split == "train") & data.df.measured]
    pca = PCA(EMB_PCA, random_state=SEED).fit(data.emb[train_rows])
    scale = np.concatenate(data.tokens([s for k in range(5) for s in data.draw("train", np.random.default_rng(k))], pca))
    mean, std = scale.mean(0), scale.std(0) + 1e-6

    def fixed(split, seeds):
        s = [x for k in seeds for x in data.draw(split, np.random.default_rng(10_000 + k))]
        return s, np.array([x["y"] for x in s])

    val_s, val_y = fixed("val", range(4))  # four follow-up scenarios per validation lesion
    vx, vm = pad(data.tokens(val_s, pca), mean, std)
    print("training", MEMBERS, "members")
    members = [train_member(k, data, pca, mean, std, (vx, vm, val_y), args.epochs) for k in range(MEMBERS)]
    net = Ensemble(members).eval()

    def infer(samples):
        x, m = pad(data.tokens(samples, pca), mean, std)
        with torch.no_grad():
            r = [f(x, m) for f in members]
        return (np.stack([a[0].numpy() for a in r], 1).astype(np.float64), np.stack([a[1].numpy() for a in r], 1).astype(np.float64),
                np.stack([a[2].numpy() for a in r], 1))

    # ---- validation: temperature, thresholds
    vr, vc, _ = infer(val_s)
    temp = fit_temperature(vr, val_y)
    ctemp = fit_temperature(vc, np.array([s["progress"] for s in val_s]))
    vp = sigmoid(vr / temp).mean(1)
    t1 = float(np.quantile(vp[val_y == 1], 0.05))    # at most 5 % of progressed lesions below t1 (routine)
    t2 = float(np.quantile(vp[val_y == 0], 0.95))    # at most 5 % of unchanged benign lesions above t2 (specialist)
    t1, t2 = min(t1, t2), max(t1, t2)

    # ---- calibration split: conformal quantile (one scenario per lesion, so the scores are independent), disagreement
    cal_s, cal_y = fixed("cal", [0])
    cr, _, _ = infer(cal_s)
    cp = sigmoid(cr / temp).mean(1)
    score = 1 - np.where(cal_y == 1, cp, 1 - cp)
    n = len(score)
    q_hat = float(np.sort(score)[min(n, int(np.ceil((n + 1) * (1 - ALPHA)))) - 1])
    meta = {"temperature": temp, "change_temperature": ctemp, "thresholds": {"t1": t1, "t2": t2},
            "conformal": {"alpha": ALPHA, "q_hat": q_hat, "n_calibration": n}, "tau_mi": 1.0, "token_clip": CLIP}
    att0 = np.zeros((MEMBERS, 2))
    mi = np.array([gate(a, a, att0, meta).disagreement for a in cr])
    meta["tau_mi"] = float(np.quantile(mi, 0.98))  # the 2 % of calibration lesions on which the members disagree most

    # ---- test: the 430 ISIC 2017 images, one scenario per lesion
    te_s, te_y = fixed("test", [0])
    tr_s, tr_y = fixed("train", range(3))
    r, c, att = infer(te_s)
    p = sigmoid(r / temp).mean(1)
    sc = StandardScaler().fit(change_table(data, tr_s))
    lr = LogisticRegression(C=0.03, max_iter=5000, class_weight="balanced").fit(sc.transform(change_table(data, tr_s)), tr_y)
    base = {
        "Sequence model (GRU ensemble)": p,
        "Change features only (logistic regression)": lr.decision_function(sc.transform(change_table(data, te_s))),
        "Single image: classifier on the latest visit": data.df.logit.to_numpy()[[s["rows"][-1] for s in te_s]],
        "Simple rule: area growth": growth(data, te_s)}
    names = list(base)
    ci, _ = boot(te_y, *base.values())
    table = pd.DataFrame([{"model": k, "auroc": roc_auc_score(te_y, s), "lo": ci[i][0], "hi": ci[i][1],
                           "auprc": average_precision_score(te_y, s), "sens_at_spec90": sens_at_spec(te_y, s, 0.9)}
                          for i, (k, s) in enumerate(base.items())]).set_index("model")
    diffs = {k: boot(te_y, p, base[k])[1] for k in names[1:]}
    # repeated scenario draws: how much the score depends on which lesions were drawn to progress
    reps = []
    for k in range(1, 11):
        s, y = fixed("test", [k])
        reps.append(roc_auc_score(y, sigmoid(infer(s)[0] / temp).mean(1)))

    dec = [gate(r[i], c[i], att[i, :, :len(te_s[i]["rows"])], meta) for i in range(len(te_s))]
    cover = np.mean([("progressed" if y else "stable") in d.conformal_set for d, y in zip(dec, te_y)])
    res = pd.DataFrame(dict(y=te_y, melanoma=[s["melanoma"] for s in te_s], progress=[s["progress"] for s in te_s],
                            kind=[s["kind"] for s in te_s], visits=[len(s["rows"]) for s in te_s], p=p,
                            change=[d.change for d in dec], disagreement=[d.disagreement for d in dec],
                            outcome=["withheld (referral)" if d.category is None else d.category for d in dec],
                            image_id=[s["image_id"] for s in te_s]))
    res["truth"] = np.select([(res.melanoma == 1) & (res.progress == 1), res.melanoma == 1, res.progress == 1,
                              res.kind == "benign_growth"],
                             ["melanoma, changing", "melanoma, no visible change", "benign, suspicious change",
                              "benign, slow even growth"], "benign, stable")
    cross = pd.crosstab(res.truth, res.outcome)
    by_visits = {int(k): round(float(roc_auc_score(g.y, g.p)), 4) for k, g in res.groupby("visits")}
    change_auc = float(roc_auc_score(res.progress, res.change))
    metrics = {"test_lesions": len(te_y), "progressed": int(te_y.sum()), "table": json.loads(table.to_json(orient="index")),
               "auroc_difference_ci": {k: list(map(float, v)) for k, v in diffs.items()},
               "auroc_10_other_scenarios": {"mean": float(np.mean(reps)), "min": float(min(reps)), "max": float(max(reps))},
               "ece": ece(te_y, p), "conformal_coverage": float(cover), "auroc_by_number_of_visits": by_visits,
               "auroc_visible_change": change_auc, "outcomes": json.loads(cross.to_json(orient="index"))}
    print("\nISIC 2017 test lesions:", len(te_y), "| progressed:", int(te_y.sum()))
    print(table.round(3).to_string())
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("table", "outcomes")}, indent=1))
    print("thresholds", {k: meta[k] for k in ("temperature", "thresholds", "conformal", "tau_mi")})
    print(cross.to_string())

    # ---- export
    np.savez(out / "sequence_preprocess.npz", pca_mean=pca.mean_.astype(np.float32), token_mean=mean.astype(np.float32),
             pca_components=pca.components_.astype(np.float32), token_std=std.astype(np.float32))
    dummy = torch.randn(1, 3, TOKEN_DIM)
    torch.onnx.export(net, (dummy,), str(out / "sequence.onnx"), input_names=["tokens"], opset_version=17, dynamo=False,
                      output_names=["risk_logits", "change_logits", "attention"],
                      dynamic_axes={"tokens": {1: "visits"}, "attention": {2: "visits"}})
    meta.update({
        "image_checks": image_checks(), "component": "sequence", "file": "sequence.onnx", "preprocess": "sequence_preprocess.npz",
        "architecture": f"{MEMBERS} x [linear {TOKEN_DIM}->{HIDDEN}, GRU-{HIDDEN}, attention pooling, risk + change heads]",
        "input": {"token_dim": TOKEN_DIM, "max_visits": 6, "builder": "app/longitudinal/tokens.py"},
        "target": "progressed = melanoma OR suspicious change (Week 4 M8 / Week 9 endpoint A)",
        "data": "SIMULATED follow-up of public ISIC images (training/sequence/build_sequences.py); no real serial data",
        "training": {"loss": "focal (gamma 2) + 0.5 x change BCE", "p_progress": {"melanoma": P_MEL, "benign": P_BEN},
                     "lesions": {k: int(v) for k, v in data.lesions.split.value_counts().items()}},
        "metrics_test": metrics, "torch_version": torch.__version__, "created": time.strftime("%Y-%m-%d %H:%M"),
        "licence_note": "Trained on ISIC 2017-2020 challenge data (CC BY-NC, research use only). Not validated for clinical use."})
    (out / "sequence.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    res.to_csv(out / "sequence_test_per_lesion.csv", index=False)

    # ---- the exported files must give the same answer as PyTorch, for every sequence length
    prod, worst = SequenceModel(out), 0.0
    months, logit = data.df.month.to_numpy(), data.df.logit.to_numpy()
    for i in range(0, len(te_s), 7):
        rows = te_s[i]["rows"]
        d, _ = prod.predict(data.emb[rows], logit[rows], data.feats[rows], months[rows] - months[rows[0]])
        worst = max(worst, abs(d.risk - p[i]))
        assert d.category == dec[i].category
    print(f"exported model vs PyTorch: max risk difference {worst:.1e}; {time.time() - t0:.0f} s in total")
    assert worst < 1e-3


if __name__ == "__main__":
    main()
