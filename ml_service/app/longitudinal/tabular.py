"""Model v3 scoring with numpy only (training/v3/PROTOCOL.md, "Shipping"): no scikit-learn in the ml-service.

The stage-1 members are exported by training/v3/export.py as JSON: gradient-boosting or random-forest trees
(feature, threshold, children, which way a missing value goes, leaf value) or a logistic regression (median
imputation, missing-value indicators, scaler, coefficients). Stage 2 is a logistic regression on three logits.
training/v3/train.py checks that these functions match scikit-learn 1.5.2 to 1e-9 on every row before freezing.
"""
import numpy as np

from .decision import _entropy

LOGIT_CLIP = 1e-6


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))


def logit(p, clip: float = LOGIT_CLIP):
    p = np.clip(np.asarray(p, np.float64), clip, 1 - clip)
    return np.log(p / (1 - p))


def _leaves(tree: dict, X: np.ndarray) -> np.ndarray:
    """Index of the leaf each row ends in. A leaf has left == -1. Missing values follow `missing_left`."""
    feat = np.asarray(tree["feature"], np.int64)
    thr = np.asarray(tree["threshold"], np.float64)
    left = np.asarray(tree["left"], np.int64)
    right = np.asarray(tree["right"], np.int64)
    miss = np.asarray(tree["missing_left"], bool)
    rows = np.arange(len(X))
    node = np.zeros(len(X), np.int64)
    while True:
        active = left[node] >= 0
        if not active.any():
            return node
        x = X[rows, feat[node]]
        go_left = np.where(np.isnan(x), miss[node], x <= thr[node])
        node = np.where(active, np.where(go_left, left[node], right[node]), node)


def member_proba(member: dict, X) -> np.ndarray:
    """Melanoma probability of one stage-1 member for rows X (n, features), NaN for missing."""
    X = np.asarray(X, np.float64)
    kind = member["type"]
    if kind == "boosting":
        raw = np.full(len(X), float(member["baseline"]))
        for t in member["trees"]:
            raw += np.asarray(t["value"], np.float64)[_leaves(t, X)]
        return expit(raw)
    if kind == "forest":
        X32 = X.astype(np.float32)  # scikit-learn trees compare float32 inputs with float64 thresholds
        total = np.zeros(len(X))
        for t in member["trees"]:
            total += np.asarray(t["value"], np.float64)[_leaves(t, X32)]
        return total / len(member["trees"])
    if kind == "logistic":
        miss = np.isnan(X)
        Z = np.where(miss, np.asarray(member["impute"], np.float64), X)
        ind = miss[:, np.asarray(member["indicator_features"], np.int64)].astype(np.float64)
        Z = np.concatenate([Z, ind], axis=1)
        Z = (Z - np.asarray(member["mean"])) / np.asarray(member["scale"])
        return expit(Z @ np.asarray(member["coef"], np.float64) + float(member["intercept"]))
    raise ValueError(f"unknown member type {kind!r}")


def stage1(members: list[dict], X) -> np.ndarray:
    """(members, n) stage-1 probabilities."""
    return np.stack([member_proba(m, X) for m in members])


def stage2(s2: dict, p_last, p_max, p1) -> np.ndarray:
    """Final melanoma probability from logit(p_last), logit(p_max) and the stage-1 logit."""
    clip = s2.get("logit_clip", LOGIT_CLIP)
    z = np.stack([logit(p_last, clip), logit(p_max, clip), logit(p1, clip)], axis=-1)
    z = (z - np.asarray(s2["mean"])) / np.asarray(s2["scale"])
    return expit(z @ np.asarray(s2["coef"], np.float64) + float(s2["intercept"]))


def score(members: list[dict], s2: dict, X, p_last, p_max) -> tuple[np.ndarray, np.ndarray]:
    """Risk (stage 2 on the mean stage-1 probability) and the 5 final member scores (each member through stage 2)."""
    P1 = stage1(members, X)
    risk = stage2(s2, p_last, p_max, P1.mean(0))
    finals = np.stack([stage2(s2, p_last, p_max, p) for p in P1])
    return risk, finals


def mutual_information(P) -> np.ndarray:
    """Between members (rows of P), in bits, as v2's decision.gate: H(mean) - mean H(member), at least 0."""
    P = np.asarray(P, np.float64)
    return np.maximum(0.0, _entropy(P.mean(0)) - _entropy(P).mean(0))


def relative_disagreement(P) -> np.ndarray:
    """Mutual information divided by the entropy of the mean member score (PROTOCOL amendment, 23 Dec 2026): the share
    of the total uncertainty that comes from the members disagreeing, between 0 and 1."""
    P = np.asarray(P, np.float64)
    h = _entropy(P.mean(0))
    return np.where(h > 0, mutual_information(P) / np.where(h > 0, h, 1.0), 0.0)
