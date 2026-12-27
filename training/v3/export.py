"""Exports fitted scikit-learn 1.5.2 models to the JSON that ml_service/app/longitudinal/tabular.py scores with numpy.

Only reads fitted attributes; nothing here is used at serving time.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline


def _hgb(m: HistGradientBoostingClassifier) -> dict:
    trees = []
    for (pred,) in m._predictors:
        n = pred.nodes
        leaf = n["is_leaf"].astype(bool)
        trees.append(dict(feature=np.where(leaf, 0, n["feature_idx"].astype(np.int64)).tolist(), threshold=n["num_threshold"].tolist(),
                          left=np.where(leaf, -1, n["left"].astype(np.int64)).tolist(), right=np.where(leaf, -1, n["right"].astype(np.int64)).tolist(),
                          missing_left=n["missing_go_to_left"].astype(bool).tolist(), value=n["value"].tolist()))
    return dict(type="boosting", baseline=float(np.ravel(m._baseline_prediction)[0]), trees=trees)


def _forest(m: RandomForestClassifier) -> dict:
    assert list(m.classes_) == [0, 1]
    trees = []
    for est in m.estimators_:
        t = est.tree_
        leaf = t.children_left < 0
        v = t.value[:, 0, :]
        trees.append(dict(feature=np.where(leaf, 0, t.feature).tolist(), threshold=t.threshold.tolist(),
                          left=np.where(leaf, -1, t.children_left).tolist(), right=np.where(leaf, -1, t.children_right).tolist(),
                          missing_left=np.asarray(t.missing_go_to_left).astype(bool).tolist(),
                          value=(v[:, 1] / v.sum(1)).tolist()))
    return dict(type="forest", trees=trees)


def _logistic(p: Pipeline) -> dict:
    imp, sc, lr = p.steps[0][1], p.steps[1][1], p.steps[2][1]
    ind = imp.indicator_.features_ if imp.indicator_ is not None else np.array([], int)
    assert len(imp.statistics_) == imp.n_features_in_, "a feature was empty in training"
    return dict(type="logistic", impute=imp.statistics_.tolist(), indicator_features=np.asarray(ind).tolist(),
                mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))


def export(m) -> dict:
    if isinstance(m, HistGradientBoostingClassifier):
        return _hgb(m)
    if isinstance(m, RandomForestClassifier):
        return _forest(m)
    if isinstance(m, Pipeline):
        return _logistic(m)
    raise TypeError(type(m))


def export_stage2(scaler, lr, clip: float) -> dict:
    return dict(inputs=["logit(p_last)", "logit(p_max)", "logit(stage-1 probability)"], logit_clip=clip,
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coef=lr.coef_[0].tolist(),
                intercept=float(lr.intercept_[0]))
