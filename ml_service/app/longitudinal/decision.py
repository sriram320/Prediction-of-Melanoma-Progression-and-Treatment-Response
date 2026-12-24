"""Sequence model and uncertainty gate (Week 6, Algorithms 3 and 4).

sequence.onnx takes the standardised visit tokens (1, T, TOKEN_DIM) and returns, for each of the ensemble members, a
progression logit, a visible-change logit and the visit attention. sequence.json holds every number used below, so a
retrained model needs no code change.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .tokens import raw_tokens, select_visits


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def _entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@dataclass
class Decision:
    risk: float
    change: float
    uncertainty: float               # binary entropy of the risk, 0-1
    disagreement: float              # mutual information between the ensemble members
    conformal_set: list[str]
    attention: np.ndarray            # one weight per visit given to the model
    category: str | None             # None when any reason code is set
    reasons: list[str] = field(default_factory=list)
    category_by_score: str = ""      # by the cut-offs alone, also when the category is withheld


def conformal_outcomes(risk: float, conformal: dict) -> list[str]:
    """Every outcome that cannot be ruled out: those whose score, 1 - its probability, is at most the quantile.

    `quantiles` holds one quantile per true outcome (class-conditional, model v2); without it, `q_hat` is used for both
    outcomes (marginal, model 0.1.0). Anything but exactly one outcome ends in a referral.
    """
    q = conformal.get("quantiles") or dict.fromkeys(("stable", "progressed"), conformal["q_hat"])
    return [name for name, p in (("stable", 1 - risk), ("progressed", risk)) if 1 - p <= q[name]]


def gate(member_logits, change_logits, attention, meta: dict, reasons=()) -> Decision:
    """member_logits, change_logits: (members,); attention: (members, T); reasons: flags raised before the model."""
    p_j = _sigmoid(np.asarray(member_logits, np.float64) / meta["temperature"])
    risk = float(p_j.mean())
    mi = max(0.0, float(_entropy(risk) - _entropy(p_j).mean()))
    conformal = conformal_outcomes(risk, meta["conformal"])
    reasons = list(reasons)
    if len(conformal) != 1:
        reasons.append("ambiguous_prediction")
    if mi > meta["tau_mi"]:
        reasons.append("model_disagreement")
    t1, t2 = meta["thresholds"]["t1"], meta["thresholds"]["t2"]
    category = "routine_monitoring" if risk < t1 else "shortened_interval" if risk < t2 else "specialist_referral"
    return Decision(risk=risk, change=float(_sigmoid(np.asarray(change_logits) / meta["change_temperature"]).mean()),
                    uncertainty=float(_entropy(risk)), disagreement=mi, conformal_set=conformal,
                    attention=np.asarray(attention).mean(0), category=None if reasons else category, reasons=reasons,
                    category_by_score=category)


class SequenceModel:
    def __init__(self, model_dir: Path):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # tiny model
        self.session = ort.InferenceSession(str(model_dir / "sequence.onnx"), opts, providers=["CPUExecutionProvider"])
        self.meta = json.loads((model_dir / "sequence.json").read_text(encoding="utf-8"))
        pre = np.load(model_dir / "sequence_preprocess.npz")
        self.pca_mean, self.pca_components = pre["pca_mean"], pre["pca_components"]
        self.mean, self.std = pre["token_mean"], pre["token_std"]

    def tokens(self, emb, p_logit, feats, months) -> np.ndarray:
        x = raw_tokens(np.asarray(emb), p_logit, feats, months, self.pca_mean, self.pca_components)
        return np.clip((x - self.mean) / self.std, -self.meta["token_clip"], self.meta["token_clip"]).astype(np.float32)

    def predict(self, emb, p_logit, feats, months, reasons=()) -> tuple[Decision, list[int]]:
        """Inputs: one row per visit, oldest first. Also returns the indices of the visits the model used."""
        keep = select_visits(len(months))
        emb, p_logit, feats, months = (np.asarray(v)[keep] for v in (emb, p_logit, feats, months))
        x = self.tokens(emb, p_logit, feats, months)
        risk, change, att = self.session.run(None, {"tokens": x[None]})
        return gate(risk[0], change[0], att[0], self.meta, reasons), keep
