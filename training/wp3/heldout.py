"""WP3 held-out test (training/wp3/PROTOCOL_test.md). Two modes:

    python training/wp3/heldout.py freeze   # refit Model A on training patients, cut-off from OOF, checksum
    python training/wp3/heldout.py score    # score the held-out patients ONCE; refuses to run twice

Nothing here changes the model or the cut-off after the held-out scores are written.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp3  # noqa: E402  (load, split, features, make, oof_scores, auroc, pauc80, boot)
from common import Log  # noqa: E402
from features import folds  # noqa: E402
import sklearn  # noqa: E402

MODEL_FILE = wp3.DATA / "model_A_frozen.pkl"
FROZEN = HERE / "frozen_model_A.json"
RESULTS = wp3.OUT / "heldout_results.json"
SETTING = {"max_depth": 3, "max_iter": 200}
FAMILY = "boosting"
TARGET_SENS = 0.90


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cutoff_at(scores_pos: np.ndarray, sens: float) -> float:
    return float(np.quantile(scores_pos, 1 - sens))


def prepare(log):
    d = wp3.split(wp3.load(log))
    tr = d[~d.held_out].reset_index(drop=True)
    ho = d[d.held_out].reset_index(drop=True)
    Xtr = wp3.features(tr)
    Xho = wp3.features(ho)[Xtr.columns]
    return tr, ho, Xtr.to_numpy(float), Xho.to_numpy(float), list(Xtr.columns)


def freeze(log):
    assert not FROZEN.exists(), "already frozen; a second freeze would change the test"
    tr, ho, X, Xho, cols = prepare(log)
    y, g = tr.y.to_numpy(int), tr.patient_id.astype(str).to_numpy()
    fold = folds(g, y, wp3.K, seed=0)
    state = dict(line="oof")
    oof = wp3.oof_scores(FAMILY, SETTING, X, y, fold, state, "OOF for the cut-off")
    ref = pd.read_csv(wp3.OUT / "cv_model_A.csv")
    row = ref[(ref.family == FAMILY) & (ref.setting == json.dumps(SETTING))]
    assert len(row) == 1, "setting not in cv_model_A.csv"
    diff = abs(wp3.roc_auc_score(y, oof) - float(row.auroc.iloc[0]))
    log(f"reproduction: OOF AUROC {wp3.roc_auc_score(y, oof):.6f}; saved {float(row.auroc.iloc[0]):.6f}; difference {diff:.2e}")
    if diff > 1e-9:
        log("STOPPED: the out-of-fold scores do not reproduce the saved cross-validation. Nothing is frozen.")
        sys.exit(1)
    cut = cutoff_at(oof[y == 1], TARGET_SENS)
    oof_sens = float((oof[y == 1] >= cut).mean())
    oof_spec = float((oof[y == 0] < cut).mean())
    log(f"cut-off at {TARGET_SENS:.0%} sensitivity (training OOF): {cut:.6f}; OOF sensitivity {oof_sens:.3f}, specificity {oof_spec:.3f}")
    model = wp3.make(FAMILY, SETTING, seed=0).fit(X, y)
    wp3.DATA.mkdir(parents=True, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(dict(model=model, columns=cols, family=FAMILY, setting=SETTING), f)
    frozen = dict(model="Model A (WP3): boosting, max_depth 3, max_iter 200, trained on all training patients",
                  columns=cols, cutoff=cut, cutoff_rule=f"{TARGET_SENS:.0%} sensitivity on training out-of-fold scores (5 patient folds, seed 0)",
                  oof_sensitivity=oof_sens, oof_specificity=oof_spec,
                  model_file="training/data/wp3/model_A_frozen.pkl (git-ignored)", model_sha256=sha(MODEL_FILE),
                  sklearn_version=sklearn.__version__, training_patients=int(tr.patient_id.nunique()),
                  training_lesions=int(len(tr)), held_out_patients=int(ho.patient_id.nunique()), held_out_lesions=int(len(ho)))
    FROZEN.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    log(f"frozen: model sha256 {frozen['model_sha256']}; written to {FROZEN.name}")


def score(log):
    if RESULTS.exists():
        raise SystemExit("held-out results already exist; the test is scored once and is not repeated")
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert sha(MODEL_FILE) == fz["model_sha256"], "model file does not match the frozen checksum"
    with open(MODEL_FILE, "rb") as f:
        m = pickle.load(f)["model"]
    tr, ho, X, Xho, cols = prepare(log)
    assert cols == fz["columns"], "columns changed since the freeze"
    p = m.predict_proba(Xho)[:, 1]
    y = ho.y.to_numpy(int)
    mel = ho.melanoma.to_numpy(bool)
    g = ho.patient_id.astype(str).to_numpy()
    cut = fz["cutoff"]
    site = ho.anatom_site_general.fillna("missing").to_numpy()
    src = ho.attribution.fillna("unknown").to_numpy()
    mb = mel | (y == 0)

    def metrics(idx):
        yy, pp, mm = y[idx], p[idx], mel[idx]
        out = dict(auroc=wp3.auroc(yy, pp), pauc80=wp3.pauc80(yy, pp), auprc=float(average_precision_score(yy, pp)),
                   sensitivity=float((pp[yy == 1] >= cut).mean()) if (yy == 1).any() else np.nan,
                   specificity=float((pp[yy == 0] < cut).mean()) if (yy == 0).any() else np.nan)
        keep = mm | (yy == 0)
        out["melanoma_vs_benign_auroc"] = wp3.auroc(mm[keep].astype(int), pp[keep]) if mm[keep].any() else np.nan
        out["melanoma_sensitivity"] = float((pp[mm] >= cut).mean()) if mm.any() else np.nan
        return out

    allidx = np.arange(len(y))
    point = metrics(allidx)
    bs = wp3.boot(g, seed=0)
    boots = [metrics(i) for i in bs]
    ci = {k: [float(v) for v in np.nanquantile([b[k] for b in boots], [0.025, 0.975])] for k in point}
    res = dict(frozen=fz["model_sha256"], cutoff=cut, held_out=dict(patients=int(len(set(g))), lesions=int(len(y)),
               malignant=int(y.sum()), melanoma=int(mel.sum()), benign=int((y == 0).sum())),
               metrics={k: dict(value=point[k], ci=ci[k]) for k in point}, by_site={}, by_source={})
    for s in np.unique(site):
        r = np.flatnonzero(site == s)
        n1 = int(y[r].sum())
        res["by_site"][s] = dict(lesions=len(r), malignant=n1, auroc=wp3.auroc(y[r], p[r]) if n1 >= 5 else None,
                                 specificity=float((p[r][y[r] == 0] < cut).mean()) if (y[r] == 0).any() else None)
    for s in np.unique(src):
        r = np.flatnonzero(src == s)
        n1 = int(y[r].sum())
        res["by_source"][s] = dict(lesions=len(r), malignant=n1, auroc=wp3.auroc(y[r], p[r]) if n1 >= 5 else None,
                                   specificity=float((p[r][y[r] == 0] < cut).mean()) if (y[r] == 0).any() else None)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    L = ["# WP3 held-out test: Model A, scored once", "",
         "Protocol: `training/wp3/PROTOCOL_test.md`. Model and cut-off frozen in `training/wp3/frozen_model_A.json` before scoring.", "",
         f"Held out: {res['held_out']['patients']} patients, {res['held_out']['lesions']:,} lesions, {res['held_out']['malignant']} malignant "
         f"({res['held_out']['melanoma']} melanoma), {res['held_out']['benign']:,} benign. Cut-off {cut:.4f} "
         f"({fz['cutoff_rule']}).", "",
         "| Metric | Value | 95 % interval (patient bootstrap) |", "|---|---|---|"]
    names = dict(auroc="AUROC, malignant vs benign", pauc80="pAUC above 80 % sensitivity (ISIC 2024 metric)", auprc="AUPRC",
                 sensitivity="Sensitivity at the cut-off, malignant", specificity="Specificity at the cut-off, benign",
                 melanoma_vs_benign_auroc="AUROC, melanoma vs benign", melanoma_sensitivity="Sensitivity at the cut-off, melanoma")
    for k, n in names.items():
        L.append(f"| {n} | {point[k]:.4f} | {ci[k][0]:.4f} to {ci[k][1]:.4f} |")
    L += ["", "By body site (AUROC only where 5 or more malignant lesions):", "", "| Site | Lesions | Malignant | AUROC | Specificity at cut-off |", "|---|---|---|---|---|"]
    for s, v in res["by_site"].items():
        L.append(f"| {s} | {v['lesions']} | {v['malignant']} | {'counts only' if v['auroc'] is None else round(v['auroc'], 3)} | "
                 f"{'' if v['specificity'] is None else round(v['specificity'], 3)} |")
    L += ["", "By source (attribution):", "", "| Source | Lesions | Malignant | AUROC | Specificity at cut-off |", "|---|---|---|---|---|"]
    for s, v in res["by_source"].items():
        L.append(f"| {s} | {v['lesions']} | {v['malignant']} | {'counts only' if v['auroc'] is None else round(v['auroc'], 3)} | "
                 f"{'' if v['specificity'] is None else round(v['specificity'], 3)} |")
    L.append("")
    (wp3.OUT / "heldout_results.md").write_text("\n".join(L), encoding="utf-8")
    log.header("HELD-OUT RESULT (scored once)")
    for line in L[4:4 + len(names) + 2]:
        log(line)


if __name__ == "__main__":
    mode = sys.argv[1]
    log = Log(f"wp3_heldout_{mode}")
    {"freeze": freeze, "score": score}[mode](log)
