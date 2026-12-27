"""Exact path-dependent TreeSHAP in numpy, vectorised over samples (WP2, no new package).

Algorithm 2 of Lundberg, Erion and Lee (2018), "Consistent individualized feature attribution for tree ensembles",
written for the JSON trees of training/v3/export.py plus a `cover` list (scikit-learn's weighted_n_node_samples).
Both children of every node are visited for every sample; the child a sample goes to gets "one fraction" 1 and the
other 0, so the recursion is the same for all samples and only the path weights are arrays.

Missing values follow `missing_left`, and `x <= threshold` goes left, as in ml_service/app/longitudinal/tabular.py.
"""
from math import factorial

import numpy as np


def _left(tree: dict, j: int, X: np.ndarray) -> np.ndarray:
    x = X[:, tree["feature"][j]]
    return np.where(np.isnan(x), bool(tree["missing_left"][j]), x <= tree["threshold"][j])


def _extend(D, Z, O, W, pz, po, pi):
    l, n = len(D), O.shape[1]
    D = D + [pi]
    Z = np.append(Z, pz)
    O = np.vstack([O, po[None, :]])
    W = np.vstack([W, (np.ones(n) if l == 0 else np.zeros(n))[None, :]])
    for i in range(l - 1, -1, -1):
        W[i + 1] += po * W[i] * (i + 1) / (l + 1)
        W[i] = pz * W[i] * (l - i) / (l + 1)
    return D, Z, O, W


def _unwind(D, Z, O, W, i):
    l = len(D) - 1
    nxt = W[l].copy()
    W2 = W[:l].copy()
    oi, zi = O[i], Z[i]
    on = oi != 0
    safe_o = np.where(on, oi, 1.0)
    for j in range(l - 1, -1, -1):
        t = W2[j].copy()
        a = nxt * (l + 1) / ((j + 1) * safe_o)
        b = t * (l + 1) / (zi * (l - j)) if zi != 0 else np.zeros_like(t)
        W2[j] = np.where(on, a, b)
        nxt = np.where(on, t - a * zi * (l - j) / (l + 1), nxt)
    return D[:i] + D[i + 1:], np.delete(Z, i), np.delete(O, i, axis=0), W2


def tree_shap(tree: dict, X: np.ndarray, n_features: int) -> np.ndarray:
    """SHAP values (n, n_features) of one tree; the base value is expected_value(tree)."""
    n = X.shape[0]
    phi = np.zeros((n, n_features))
    cover, value = tree["cover"], tree["value"]

    def recurse(j, D, Z, O, W, pz, po, pi):
        D, Z, O, W = _extend(D, Z, O, W, pz, po, pi)
        if tree["left"][j] < 0:
            for i in range(1, len(D)):
                w = _unwind(D, Z, O, W, i)[3].sum(0)
                phi[:, D[i]] += w * (O[i] - Z[i]) * value[j]
            return
        f = tree["feature"][j]
        gl = _left(tree, j, X).astype(float)
        iz, io = 1.0, np.ones(n)
        if f in D[1:]:
            k = D.index(f, 1)
            iz, io = Z[k], O[k].copy()
            D, Z, O, W = _unwind(D, Z, O, W, k)
        lc, rc = tree["left"][j], tree["right"][j]
        recurse(lc, D, Z, O, W, iz * cover[lc] / cover[j], io * gl, f)
        recurse(rc, D, Z, O, W, iz * cover[rc] / cover[j], io * (1.0 - gl), f)

    recurse(0, [], np.zeros(0), np.zeros((0, n)), np.zeros((0, n)), 1.0, np.ones(n), -1)
    return phi


def expected_value(tree: dict) -> float:
    leaf = np.asarray(tree["left"]) < 0
    c = np.asarray(tree["cover"], float)
    return float((c[leaf] * np.asarray(tree["value"], float)[leaf]).sum() / c[0])


def predict(tree: dict, X: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0])
    for s in range(X.shape[0]):
        j = 0
        while tree["left"][j] >= 0:
            j = tree["left"][j] if _left(tree, j, X[s:s + 1])[0] else tree["right"][j]
        out[s] = tree["value"][j]
    return out


def brute_force(tree: dict, x: np.ndarray, n_features: int) -> np.ndarray:
    """Exact Shapley values of the same path-dependent value function, by enumerating every subset of the features
    the tree uses (for checking only)."""
    used = sorted({tree["feature"][j] for j in range(len(tree["left"])) if tree["left"][j] >= 0})
    M = len(used)
    pos = {f: i for i, f in enumerate(used)}
    X1 = x[None, :]

    def v(mask, j=0):
        if tree["left"][j] < 0:
            return tree["value"][j]
        f, lc, rc = tree["feature"][j], tree["left"][j], tree["right"][j]
        if mask >> pos[f] & 1:
            return v(mask, lc if _left(tree, j, X1)[0] else rc)
        return (tree["cover"][lc] * v(mask, lc) + tree["cover"][rc] * v(mask, rc)) / tree["cover"][j]

    vals = np.array([v(m) for m in range(1 << M)])
    size = np.array([bin(m).count("1") for m in range(1 << M)])
    wt = np.array([factorial(s) * factorial(M - s - 1) / factorial(M) if s < M else 0.0 for s in range(M + 1)])
    phi = np.zeros(n_features)
    for f, i in pos.items():
        without = np.array([m for m in range(1 << M) if not m >> i & 1])
        phi[f] = float((wt[size[without]] * (vals[without | (1 << i)] - vals[without])).sum())
    return phi
