"""The frozen v3 model and the frozen wp4b warning as functions of saved per-visit measurements. Nothing is fitted here."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in ("ml_service", "vyshnavi", "training/v3", "training/wp4b"):
    sys.path.insert(0, str(REPO / p))
import warn  # noqa: E402  (training/wp4b/warn.py)
from common import WORK  # noqa: E402  (training/v3/common.py)
from diagnose import FEATS  # noqa: E402
from features import CLASSIFIER5, FEAT34, image_reasons, lesion_features, limits  # noqa: E402

from app.longitudinal import tabular  # noqa: E402


def v3(recs: list[dict]) -> pd.DataFrame:
    """Same steps as step 4 of training/v3/score_test.py, with the model files checked against frozen.json."""
    fz = json.loads((REPO / "training/v3/frozen.json").read_text(encoding="utf-8"))
    files = [*fz["stage1"]["members"], fz["stage2"]]
    for f in files:
        assert hashlib.sha256((WORK / "model" / f["file"]).read_bytes()).hexdigest() == f["sha256"], f["file"]
    members = [json.loads((WORK / "model" / m["file"]).read_text()) for m in fz["stage1"]["members"]]
    s2 = json.loads((WORK / "model" / fz["stage2"]["file"]).read_text())
    lim, rows = limits(), []
    q, th = fz["conformal"]["quantiles"], fz["thresholds"]
    assert fz["disagreement"]["measure"] == "relative"
    for rec in recs:
        f = lesion_features(rec) if not rec.get("error") else None
        reasons, risk = image_reasons(rec, f, lim), np.nan
        cat = ""
        if f is None:
            reasons = reasons or ["not_scored"]
        else:
            P = tabular.stage1(members, np.array([[f.get(k, np.nan) for k in FEAT34]], float))
            pl, pm = np.array([f["p_last"]], float), np.array([f["p_max"]], float)
            risk = float(tabular.stage2(s2, pl, pm, P.mean(0))[0])
            finals = np.stack([tabular.stage2(s2, pl, pm, p) for p in P])
            if tabular.relative_disagreement(finals)[0] > fz["disagreement"]["limit"]:
                reasons.append("model_disagreement")
            if sum(1 - p <= q[n] for n, p in (("benign", 1 - risk), ("melanoma", risk))) != 1:
                reasons.append("ambiguous_prediction")
            cat = "routine" if risk < th["t1"] else "shortened" if risk < th["t2"] else "specialist"
        rows.append(dict(lesion_id=rec["lesion_id"], patient_id=rec["participant_id"], risk=risk, category_no_checks=cat,
                         reasons=";".join(reasons), outcome="no category" if reasons else cat))
    return pd.DataFrame(rows)


def wp4b(recs: list[dict]) -> pd.DataFrame:
    """The frozen warning: same table as diagnose.visits() and same scoring as warn.py. `judged` False = photos do not line up."""
    rows, few = [], []
    for rec in recs:
        seen = [v for v in rec.get("visits") or [] if v.get("found") and v.get("feats")]
        if len(seen) < 2:
            few.append(dict(lesion_id=rec["lesion_id"], patient_id=rec["participant_id"], judged=False, warned=False))
            continue
        for k, v in enumerate(seen):
            prev, base = v.get("change_prev") or {}, v.get("change_base") or {}
            rows.append(dict(lesion=rec["lesion_id"], patient=str(rec["participant_id"]), label=0, k=k, n=len(seen), years=(v["day"] - seen[0]["day"]) / 365.25,
                             size=0.5 * np.log(v["area_frac"]), pattern_prev=prev.get("pattern_change", np.nan), iou_prev=prev.get("outline_iou", np.nan),
                             pattern_base=base.get("pattern_change", np.nan), ncc_base=base.get("align_ncc", np.nan), **{f: v["feats"][f] for f in FEATS}))
    table = pd.DataFrame(rows)
    old, warn.visits = warn.visits, lambda split: table
    try:
        L = warn.Lesions("given")
    finally:
        warn.visits = old
    m = json.loads(warn.FROZEN.read_text(encoding="utf-8"))
    ids = sorted(table.lesion.unique())
    out = pd.DataFrame(dict(lesion_id=ids, patient_id=L.patient, judged=L.judged, warned=warn.warned(m["candidate"], L, m), warn_score=warn.score(m["candidate"], L, m)))
    return pd.concat([out, pd.DataFrame(few)], ignore_index=True)
