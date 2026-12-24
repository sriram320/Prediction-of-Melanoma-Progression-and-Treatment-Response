"""The explanations are reruns of the real model. Each one is checked against running the model on the changed input directly."""
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
from app import adapters  # noqa: E402
from app.contract import LesionSequenceInput  # noqa: E402
from app.longitudinal import why  # noqa: E402
from app.longitudinal.tokens import FEATURES  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "ml_service" / "models" / "melanotrack-longitudinal"
DEMO = REPO / "training" / "data" / "demo_simulated"


@pytest.fixture(scope="module", params=["v2", "v3"])
def adapter(request):
    folder = MODELS / request.param
    if not all((folder / f).is_file() for f in adapters.required_files(folder)):
        pytest.skip(f"model {request.param} not installed")
    from app.adapters.followup import FollowupAdapter
    from app.adapters.longitudinal import LongitudinalAdapter
    a = FollowupAdapter() if request.param == "v3" else LongitudinalAdapter()
    a.load(folder)
    return a


@pytest.fixture(scope="module")
def case(adapter):
    """The stable demo case (three visits): (photos as the adapter gets them, days)."""
    if not (DEMO / "demo.json").exists():
        pytest.skip("demo photos not made on this computer")
    e = next(e for e in json.loads((DEMO / "demo.json").read_text(encoding="utf-8")) if len(e["visits"]) == 3)
    decode = getattr(adapter, "decode", lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
    days = [round(v["month"] * 30.44) for v in e["visits"]]
    return [decode((DEMO / v["file"]).read_bytes()) for v in e["visits"]], [d - days[0] for d in days]


def run(adapter, photos, days, keep=None):
    keep = range(len(photos)) if keep is None else keep
    first = days[keep[0]]
    visits = [{"visit_id": f"v{k}", "visit_date": date(2025, 1, 1) + timedelta(days=days[k]), "days_since_baseline": days[k] - first,
               "images": [{"image_id": f"i{k}", "modality": "dermoscopic", "sha256": str(k)}]} for k in keep]
    return adapter.predict(LesionSequenceInput(lesion_ref="T", visits=visits, clinical={}), {f"i{k}": photos[k] for k in keep})


def test_leaving_out_a_visit_is_the_same_as_analysing_the_other_visits(adapter, case):
    full = run(adapter, *case)
    assert full.risk_category is not None
    effects = {e.key: e for e in full.score_effects if e.kind == "visit"}
    assert set(effects) == {"v0", "v1", "v2"}
    for k in range(3):
        without = run(adapter, *case, keep=[i for i in range(3) if i != k])
        assert effects[f"v{k}"].score_without == pytest.approx(without.risk_score, abs=1e-4 if adapter.version == "v2" else 1e-6)
        if without.risk_category is not None:
            assert effects[f"v{k}"].category_without == without.risk_category
        assert not [e for e in without.score_effects if e.kind == "visit"]  # two visits: a single one alone has no score


def test_every_property_has_one_effect_and_a_withheld_result_has_none(adapter, case, monkeypatch):
    groups = {"v2": [*why.V2_GROUPS, "image"], "v3": ["size", *why.V3_GROUPS, "pattern", "outline", "image", "image_level", "schedule", "alignment"]}
    full = run(adapter, *case)
    assert sorted(e.key for e in full.score_effects if e.kind != "visit") == sorted(groups[adapter.version])
    out = run(adapter, *case)
    assert out.model_dump() == full.model_dump()  # explaining a result leaves nothing behind that changes the next one
    if adapter.version == "v3":
        monkeypatch.setitem(adapter.limits, "sharpness_min", 1e9)
    else:
        monkeypatch.setitem(adapter.checks, "sharpness_min", 1e9)
    blurred = run(adapter, *case)
    assert blurred.risk_category is None and blurred.score_effects == []
    assert blurred.reason_image_ids["low_image_quality"] == ["i0", "i1", "i2"]


def test_v2_sets_back_only_the_named_measurements():
    rng = np.random.default_rng(0)
    emb, logit, feats = rng.normal(size=(3, 256)), rng.normal(size=3), rng.uniform(1, 5, (3, 29))
    for key, (e, p, f) in why.v2_unchanged(emb, logit, feats):
        if key == "image":
            assert (e == emb[0]).all() and (p == logit[0]).all() and (f == feats).all()
            continue
        cols = np.isin(FEATURES, why.V2_GROUPS[key])
        assert (f[:, cols] == feats[0, cols]).all() and (f[:, ~cols] == feats[:, ~cols]).all() and e is emb and p is logit


def test_v3_sets_back_only_the_named_inputs():
    from app.longitudinal.followup import CHANGE, SCALE_FREE
    names = ["p_last", "p_max", "p_first", "months", "n_visits", "log_area_frac_change", "chg_pattern_max_step", *(f"chg_{k}" for k in CHANGE),
             *(f"d_{k}" for k in SCALE_FREE), *(f"last_{k}" for k in SCALE_FREE)]
    f = {n: 10.0 + i for i, n in enumerate(names)}
    changed = {key: {n for n in names if g[n] != f[n]} for key, g in [*why.v3_unchanged(f), *why.v3_typical(f)]}
    assert changed["size"] == {"log_area_frac_change"} and changed["dark"] == {"d_dark_frac", "last_dark_frac"}
    assert changed["schedule"] == {"n_visits", "months"} and changed["image_level"] == {"p_last", "p_max"}
    g = dict(why.v3_unchanged(f))["asymmetry"]
    assert g["d_asymmetry"] == 0 and g["last_asymmetry"] == f["last_asymmetry"] - f["d_asymmetry"]  # the first visit's value
    untouched = set(names) - set().union(*changed.values())
    assert untouched == {"p_first", "chg_align_ok"}  # every other input of the model is explained
