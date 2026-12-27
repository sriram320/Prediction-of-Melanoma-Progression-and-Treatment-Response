"""The 3D body scan model. All inputs here are made up; training/wp3/export_website.py parity checks the real held-out lesions."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import tbp
from app.main import app

FOLDER = Path(__file__).resolve().parents[1] / "models" / tbp.NAME / tbp.VERSION
needs_model = pytest.mark.skipif(not (FOLDER / tbp.FILE).exists(), reason="3D body scan model not installed")
REFERENCE = json.loads(Path(__file__).with_name("tbp_reference.json").read_text(encoding="utf-8"))


@pytest.fixture
def model():
    return tbp.TbpModel(FOLDER)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODELS_ROOT", str(FOLDER.parents[1]))
    tbp.get_model.cache_clear()
    yield TestClient(app)  # without the lifespan: the photo models are not loaded
    tbp.get_model.cache_clear()


def row(model, **changes) -> dict[str, str]:
    """A made-up lesion: the middle training value everywhere."""
    typical = dict(zip(model.columns, model.typical))
    r = {c: repr(float(typical[c])) for c in model.measured}
    return {**r, "age_approx": "60", "sex": "male", "anatom_site_general": "posterior torso", "tbp_tile_type": "3D: XP", **changes}


@needs_model
def test_scores_equal_the_frozen_scikit_learn_model(model):
    X = np.array([[np.nan if v is None else v for v in r] for r in REFERENCE["X"]], float)
    np.testing.assert_allclose(model.scores(X), REFERENCE["score"], rtol=0, atol=1e-12)


@needs_model
def test_a_row_becomes_the_same_inputs_as_in_training(model):
    x, errors = model.parse(row(model))
    assert not errors
    np.testing.assert_array_equal(x, model.typical)
    x, errors = model.parse(row(model, anatom_site_general="head/neck", sex="female", tbp_tile_type="3D: white", age_approx=""))
    v = dict(zip(model.columns, x))
    assert not errors and v["site_head_neck"] == 1 and v["site_posterior_torso"] == 0 and v["sex_male"] == 0 and v["tile_xp"] == 0 and np.isnan(v["age"])
    v = dict(zip(model.columns, model.parse(row(model, anatom_site_general="", sex=""))[0]))
    assert v["site_missing"] == 1 and sum(v[c] for c in tbp.SITES.values()) == 0 and np.isnan(v["sex_male"])


@needs_model
@pytest.mark.parametrize("change,problem", [({"tbp_lv_A": ""}, "tbp_lv_A is missing"), ({"tbp_lv_A": "abc"}, "not a number"), ({"tbp_lv_A": "nan"}, "not a number"),
                                            ({"tbp_lv_A": "inf"}, "not a number"), ({"sex": "x"}, "sex must be"), ({"anatom_site_general": "nose"}, "anatom_site_general must be"),
                                            ({"tbp_tile_type": ""}, "tbp_tile_type must be"), ({"age_approx": "old"}, "age_approx is not a number")])
def test_a_wrong_row_gets_no_score_and_says_why(model, change, problem):
    bad, good = model.score_rows([row(model, **change), row(model)])
    assert bad["score"] is None and bad["flagged"] is None and bad["effects"] == [] and problem in bad["errors"][0]
    assert good["score"] is not None and good["errors"] == []


@needs_model
def test_what_moved_the_score_is_a_real_rerun(model):
    big = row(model, tbp_lv_areaMM2="80", tbp_lv_minorAxisMM="9", tbp_lv_perimeterMM="40", clin_size_long_diam_mm="12", tbp_lv_deltaL="-25")
    out = model.score_rows([big])[0]
    effects = {e["key"]: e["score_without"] for e in out["effects"]}
    assert set(effects) == set(tbp.GROUPS)
    without_size = model.score_rows([row(model, tbp_lv_deltaL="-25")])[0]["score"]  # only the size back to the middle value
    assert effects["size"] == without_size
    assert effects["age"] == effects["sex"] == effects["place"] == out["score"]  # already at the middle value: nothing moves


@needs_model
def test_flag_head_and_neck_and_values_outside_training(model, monkeypatch):
    out = model.score_rows([row(model)])[0]
    monkeypatch.setattr(model, "cutoff", out["score"] - 1e-3)
    assert model.score_rows([row(model)])[0]["flagged"] is True and out["flagged"] is False and not out["head_neck"]
    odd = model.score_rows([row(model, tbp_lv_areaMM2="5000", anatom_site_general="head/neck")])[0]
    assert odd["outside_training"] == ["tbp_lv_areaMM2"] and odd["head_neck"] and odd["score"] is not None


@needs_model
def test_a_changed_model_file_is_not_loaded(tmp_path):
    (tmp_path / tbp.FILE).write_bytes((FOLDER / tbp.FILE).read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="checksum"):
        tbp.TbpModel(tmp_path)


@needs_model
def test_the_service_answers_and_limits_the_rows(client, model):
    info = client.get("/tbp/info").json()
    assert info["installed"] and info["columns"] == model.required and len(info["columns"]) == 36 and info["cutoff"] == pytest.approx(0.167917366)
    r = client.post("/tbp/score", json={"rows": [row(model)]})
    assert r.status_code == 200 and r.json()["model_name"] == "melanotrack-3d-tbp" and len(r.json()["lesions"]) == 1
    assert client.post("/tbp/score", json={"rows": [row(model)] * (tbp.MAX_LESIONS + 1)}).status_code == 422


def test_without_the_file_there_is_no_score(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path))
    tbp.get_model.cache_clear()
    assert client.get("/tbp/info").json()["installed"] is False
    assert client.post("/tbp/score", json={"rows": [{"a": "1"}]}).status_code == 503
