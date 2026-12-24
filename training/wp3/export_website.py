"""WP3 on the website: the frozen Model A as JSON (no scikit-learn in the ml-service), its parity, and random example lesions.

    D:\\ml-venv\\Scripts\\python.exe training\\wp3\\export_website.py export     # ml_service/models/melanotrack-3d-tbp/v1/model.json
    D:\\ml-venv\\Scripts\\python.exe training\\wp3\\export_website.py parity     # every held-out lesion against the frozen model
    D:\\ml-venv\\Scripts\\python.exe training\\wp3\\export_website.py reference  # ml_service/tests/tbp_reference.json (made-up inputs)
    D:\\ml-venv\\Scripts\\python.exe training\\wp3\\export_website.py examples   # training/data/wp3/website_examples.csv (git-ignored)

Nothing is fitted. No score of a single held-out lesion was stored when the model was tested, so `parity` compares the website's score of every
held-out lesion with the frozen model file itself, and the totals with results/wp3_2026-12-24/heldout_results.json.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import wp3  # noqa: E402  (data, split and features, unchanged)
from export import export as to_json  # noqa: E402  (training/v3/export.py)

MODEL = REPO / "ml_service" / "models" / "melanotrack-3d-tbp" / "v1" / "model.json"
RAW = ["clin_size_long_diam_mm", "age_approx", "sex", "anatom_site_general", "tbp_tile_type"]  # besides the tbp_lv_* measurements
N_EXAMPLES, SEED = 5, 0


def data():
    d = wp3.split(wp3.load(lambda *_: None))
    return d[~d.held_out].reset_index(drop=True), d[d.held_out].reset_index(drop=True)


def frozen():
    import hashlib
    fz = json.loads((HERE / "frozen_model_A.json").read_text(encoding="utf-8"))
    raw = (wp3.DATA / "model_A_frozen.pkl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == fz["model_sha256"], "not the frozen model"
    return fz, pickle.loads(raw)["model"]


def export():
    fz, model = frozen()
    X = wp3.features(data()[0])
    assert list(X.columns) == fz["columns"]
    typical = X.median().to_dict()  # the reference for "what moved the score": the middle training lesion
    top_site = max((c for c in X if c.startswith("site_")), key=lambda c: X[c].sum())
    typical.update({c: float(c == top_site) for c in X if c.startswith("site_")})
    out = dict(name="melanotrack-3d-tbp", version="v1", source_model_sha256=fz["model_sha256"], columns=fz["columns"], cutoff=fz["cutoff"], cutoff_rule=fz["cutoff_rule"],
               typical=typical, training_range={c: [float(X[c].min()), float(X[c].max())] for c in X}, model=to_json(model))
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_bytes(json.dumps(out).encode())
    print("written", MODEL.stat().st_size, "bytes; usual site:", top_site)


def raw_rows(d: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The columns the website asks for, as a CSV file holds them."""
    return d[[c for c in columns if c.startswith("tbp_lv_")] + RAW]


def parity():
    sys.path.insert(0, str(REPO / "ml_service"))
    from app import tbp

    fz, model = frozen()
    held = data()[1]
    want = model.predict_proba(wp3.features(held).to_numpy(float))[:, 1]
    m = tbp.TbpModel(MODEL.parent)
    text = raw_rows(held, fz["columns"]).to_csv(index=False)  # through text, as an uploaded file
    import csv
    import io
    parsed = [m.parse(r) for r in csv.DictReader(io.StringIO(text))]
    errors = sum(bool(e) for _, e in parsed)
    got = m.scores(np.array([x for x, _ in parsed]))
    y, mel, site = held.y.to_numpy(int), held.melanoma.to_numpy(bool), held.anatom_site_general.fillna("missing").to_numpy()
    stored = json.loads((REPO / "results" / "wp3_2026-12-24" / "heldout_results.json").read_text(encoding="utf-8"))
    cut, keep = m.cutoff, mel | (y == 0)
    mine = dict(auroc=wp3.auroc(y, got), pauc80=wp3.pauc80(y, got), auprc=float(wp3.average_precision_score(y, got)), sensitivity=float((got[y == 1] >= cut).mean()),
                specificity=float((got[y == 0] < cut).mean()), melanoma_vs_benign_auroc=wp3.auroc(mel[keep].astype(int), got[keep]), melanoma_sensitivity=float((got[mel] >= cut).mean()))
    res = dict(lesions=len(held), rows_with_an_error=errors, largest_score_difference=float(np.abs(got - want).max()), same_side_of_cutoff=int(((got >= cut) == (want >= cut)).sum()),
               largest_difference_in_stored_totals=max(abs(mine[k] - stored["metrics"][k]["value"]) for k in mine),
               largest_difference_in_stored_site_specificity=max(abs(float((got[(site == s) & (y == 0)] < cut).mean()) - v["specificity"]) for s, v in stored["by_site"].items()),
               flagged=int((got >= cut).sum()), flagged_malignant=int(((got >= cut) & (y == 1)).sum()), malignant=int(y.sum()))
    (REPO / "results" / "wp3_2026-12-24" / "website_parity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    assert errors == 0 and res["largest_score_difference"] < 1e-9 and res["largest_difference_in_stored_totals"] < 1e-9


def reference():
    """Made-up inputs (no lesion) with the frozen scikit-learn model's scores, for ml_service/tests/test_tbp.py."""
    fz, model = frozen()
    rng, m = np.random.default_rng(SEED), json.loads(MODEL.read_text(encoding="utf-8"))
    lo, hi = np.array([m["training_range"][c] for c in m["columns"]]).T
    X = np.vstack([[m["typical"][c] for c in m["columns"]], rng.uniform(lo, hi, (30, len(lo)))])
    X[1:6, m["columns"].index("age")] = np.nan
    X[4:9, m["columns"].index("sex_male")] = np.nan
    s = model.predict_proba(X)[:, 1]
    path = REPO / "ml_service" / "tests" / "tbp_reference.json"
    path.write_text(json.dumps(dict(made_by="training/wp3/export_website.py reference: made-up inputs, no patient data",
                                    X=[[None if np.isnan(v) else float(v) for v in r] for r in X], score=s.tolist())), encoding="utf-8")
    print("written", path.name, "scores", s.min().round(4), "to", s.max().round(4))


def examples():
    fz, _ = frozen()
    held = data()[1]
    pick = np.sort(np.random.default_rng(SEED).choice(len(held), N_EXAMPLES, replace=False))  # drawn before any score is looked at
    out = raw_rows(held.iloc[pick], fz["columns"])
    out.insert(0, "lesion", [f"Held-out example {k + 1}" for k in range(N_EXAMPLES)])
    path = wp3.DATA / "website_examples.csv"
    out.to_csv(path, index=False)
    print("written", path, out.shape)


if __name__ == "__main__":
    {"export": export, "parity": parity, "examples": examples, "reference": reference}[sys.argv[1]]()
