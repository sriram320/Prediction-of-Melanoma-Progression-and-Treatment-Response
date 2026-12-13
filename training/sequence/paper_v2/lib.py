"""Shared by the paper v2 scripts: paths, scenario draws and statistics. Reuses train_sequence.py without changing it."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

import train_sequence as T  # noqa: E402
from app.longitudinal.decision import SequenceModel  # noqa: E402
from common import MODEL_DIR, REPO, WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = REPO / "training" / "data" / "paper_v2"           # downloads and intermediate files, git-ignored
OUT = REPO / "results" / "paper_v2_2026-12-13"           # named after the day the work started
MODEL_V2 = OUT / "model"                                 # git-ignored; frozen.json holds its checksums
SPLIT_CSV, FROZEN = HERE / "split_grouped.csv", HERE / "frozen.json"
V1_RESULTS = REPO / "results" / "paper_2026-12-13" / "results.json"
TARGET, TOLERANCE = 0.90, 0.02
MIN_OUTLINE_CONFIDENCE, MIN_OUTLINE_PX = 0.85, 30        # config.py trained_model_min_mask_confidence; adapters/longitudinal.py
MODEL_FILES = ("sequence.onnx", "sequence_preprocess.npz", "sequence.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(path):
    """Checksum that does not depend on Windows or Unix line endings."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def regrouped_visits(split, keep):
    """visits.npz with the split column taken from a {image_id: split} table; only the splits in keep."""
    z = np.load(WORK / "visits.npz")
    a = {k: z[k] for k in z.files}
    new = np.array([split.get(i, "excluded") for i in a["image_id"]])
    m = np.isin(new, keep)
    a["split"] = new
    return {k: v[m] for k, v in a.items()}


class Runner:
    """One saved model on one visits file."""

    def __init__(self, model_dir, visits):
        self.data, self.model = T.Visits(str(visits)), SequenceModel(model_dir)
        df = self.data.df
        self.month, self.logit, self.p_mel = df.month.to_numpy(), df.logit.to_numpy(), df.p_mel.to_numpy()

    def scenario(self, split, seeds):  # fixed() of train_sequence.py
        s = [x for k in seeds for x in self.data.draw(split, np.random.default_rng(10_000 + k))]
        return s, np.array([x["y"] for x in s])

    def decide(self, rows):
        d = self.data
        return self.model.predict(d.emb[rows], self.logit[rows], d.feats[rows], self.month[rows] - self.month[rows[0]])[0]

    def picks(self, split, seed):
        """The visits drawn per lesion BEFORE draw() drops the ones without an outline (same random numbers as draw())."""
        d, rng, out = self.data, np.random.default_rng(10_000 + seed), []
        les = d.ids(split)
        prog = rng.random(len(les)) < np.where(les.melanoma == 1, T.P_MEL, T.P_BEN)
        for row, pr in zip(les.itertuples(), prog):
            rows = d.seq[row.image_id, "prog" if pr else "calm"]
            n = int(rng.integers(2, len(rows) + 1))
            rows = rows[np.sort(rng.choice(len(rows), n, replace=False))]
            out.append(dict(image_id=row.image_id, rows=rows, kept=rows[d.df.measured.to_numpy()[rows]]))
        kept = [o for o in out if len(o["kept"]) >= 2]
        samples = d.draw(split, np.random.default_rng(10_000 + seed))
        assert [o["image_id"] for o in kept] == [s["image_id"] for s in samples]
        assert all(np.array_equal(o["kept"], s["rows"]) for o, s in zip(kept, samples))
        return kept, [o for o in out if len(o["kept"]) < 2]

    def per_visit(self, samples):
        """Risk after each visit from the second on: one row per lesion and visit, 'last' marks the lesion-level one."""
        rows = [dict(image_id=s["image_id"], source=s["source"], y=s["y"], truth=truth(s), visit=j, last=j == len(s["rows"]),
                     p=self.decide(s["rows"][:j]).risk) for s in samples for j in range(2, len(s["rows"]) + 1)]
        return pd.DataFrame(rows)


def truth(s):
    if s["melanoma"]:
        return "melanoma, changing" if s["progress"] else "melanoma, no visible change"
    return "benign, suspicious change" if s["progress"] else "benign, no suspicious change"


# ------------------------------------------------------------------ conformal sets
def quantile(scores):
    """Split-conformal quantile at 1 - alpha, as in train_sequence.py."""
    n = len(scores)
    return float(np.sort(scores)[min(n, int(np.ceil((n + 1) * TARGET))) - 1])


def scores(p, y):
    return 1 - np.where(y == 1, p, 1 - p)


def fit_conformal(p, y, variant):
    """{'stable': q0, 'progressed': q1}. marginal: one quantile for both; class_conditional: one per true class."""
    s = scores(p, y)
    if variant == "marginal":
        q = quantile(s)
        return {"stable": q, "progressed": q}
    return {"stable": quantile(s[y == 0]), "progressed": quantile(s[y == 1])}


def covered(p, y, q):
    return scores(p, y) <= np.where(y == 1, q["progressed"], q["stable"])


def set_size(p, q):
    return (p <= q["stable"]).astype(int) + (1 - p <= q["progressed"]).astype(int)


# ------------------------------------------------------------------ metrics
def log_odds(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))[:, None]


def metrics(y, p, cut, rank=None):
    """rank: the uncalibrated score, for AUROC/AUPRC when p is a monotonic calibration of it."""
    rank, flag = p if rank is None else rank, p >= cut
    tp, fn = int((flag & (y == 1)).sum()), int((~flag & (y == 1)).sum())
    fp, tn = int((flag & (y == 0)).sum()), int((~flag & (y == 0)).sum())
    sens, prec = tp / (tp + fn), tp / max(tp + fp, 1)
    return {"auroc": float(roc_auc_score(y, rank)), "auprc": float(average_precision_score(y, rank)),
            "brier": float(((p - y) ** 2).mean()), "ece": T.ece(y, p), "sensitivity": sens, "specificity": tn / (tn + fp),
            "precision": prec, "f1": 2 * prec * sens / max(prec + sens, 1e-12)}, {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
