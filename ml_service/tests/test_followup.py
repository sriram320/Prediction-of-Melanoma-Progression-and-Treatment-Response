"""Model v3 in the ml-service: the copied code, the frozen files, the adapter's rules, and parity with the stored test scores."""
import csv
import inspect
import io
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
from app import adapters  # noqa: E402
from app.adapters.followup import FollowupAdapter  # noqa: E402
from app.contract import LesionSequenceInput  # noqa: E402
from app.longitudinal import followup  # noqa: E402

from .test_longitudinal import growing_photo  # noqa: E402
from .test_mock import lesion  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
V3 = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v3"
needs_v3 = pytest.mark.skipif(not all((V3 / f).is_file() for f in adapters.required_files(V3)), reason="model v3 not installed")
STORED, IMAGES = REPO / "results" / "v3_2026-12-23" / "test_scores.csv", REPO / "training" / "data" / "v3" / "images.csv"


@pytest.fixture(scope="module")
def v3():
    a = FollowupAdapter()
    a.load(V3)
    return a


def jpeg(picture) -> bytes:
    if isinstance(picture, bytes):
        return picture
    buf = io.BytesIO()
    Image.fromarray(picture).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def run(adapter, pictures, days, modality="dermoscopic"):
    visits, images = [], {}
    for k, (p, day) in enumerate(zip(pictures, days)):
        images[f"i{k}"] = adapter.decode(p)
        visits.append({"visit_id": f"v{k}", "visit_date": date(2025, 1, 1) + timedelta(days=day), "days_since_baseline": day,
                       "images": [{"image_id": f"i{k}", "modality": modality, "sha256": str(k)}]})
    return adapter.predict(LesionSequenceInput(lesion_ref="T", visits=visits, clinical={}), images)


def test_the_copied_code_is_still_the_original():
    folder = REPO / "vyshnavi" / "real_followup"
    if not folder.exists():
        pytest.skip("only the ml-service folder is here")
    here = inspect.getsource(followup)
    align = (folder / "align.py").read_text(encoding="utf-8")
    train = (folder / "train.py").read_text(encoding="utf-8")
    assert align[align.index("CROP = 256"):].strip() in here
    assert train[train.index("def lesion_features"):train.index("def table(recs)")].strip() in here


def test_versions_choose_their_own_adapter_and_files(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_ADAPTER", "trained")
    loaded = []
    monkeypatch.setattr("app.adapters.followup.FollowupAdapter.load", lambda self, folder: loaded.append(("v3 code", folder.name)))
    monkeypatch.setattr("app.adapters.longitudinal.LongitudinalAdapter.load", lambda self, folder: loaded.append(("v2 code", folder.name)))
    for version in ("v2", "v3"):
        folder = tmp_path / adapters.TRAINED_MODEL / version
        folder.mkdir(parents=True)
        for f in adapters.required_files(folder):
            (folder / f).touch()
        monkeypatch.setenv("MODEL_VERSION", version)
        adapters.get_adapter.cache_clear()
        adapters.get_adapter()
    assert loaded == [("v2 code", "v2"), ("v3 code", "v3")]
    (tmp_path / adapters.TRAINED_MODEL / "v2" / "rejector.json").unlink()  # v3 may not run without the rejector either
    adapters.get_adapter.cache_clear()
    assert adapters.get_adapter().mock_reason == "weights_not_found"
    adapters.get_adapter.cache_clear()


@needs_v3
@pytest.mark.parametrize("name", ["frozen.json", "stage2.json", "stage1_member_3.json"])
def test_a_changed_model_file_is_not_loaded(tmp_path, name):
    for f in V3.iterdir():
        shutil.copy(f, tmp_path / f.name)
    followup.FollowupModel(tmp_path)
    (tmp_path / name).write_bytes((tmp_path / name).read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="checksum"):
        followup.FollowupModel(tmp_path)


@needs_v3
def test_limits_and_cutoffs_are_the_frozen_ones(v3):
    frozen = json.loads((REPO / "training" / "v3" / "frozen.json").read_text(encoding="utf-8"))
    for key in ("thresholds", "safety_limits", "conformal", "disagreement", "stage1", "stage2"):
        assert v3.model.meta[key] == frozen[key]


@needs_v3
def test_large_jpegs_are_reduced_for_the_model_but_not_for_the_rejector(v3):
    big = jpeg(np.random.default_rng(0).integers(0, 255, (3200, 4000, 3), dtype=np.uint8))
    full, used = v3.decode(big)
    assert full.shape == (3200, 4000, 3) and used.shape == (1600, 2000, 3)
    small = v3.decode(jpeg(lesion(60, seed=1)))
    assert small[0] is small[1]


@needs_v3
def test_the_rejector_runs_first(v3, monkeypatch):
    monkeypatch.setattr(v3, "rejector", type("R", (), {"rejects": staticmethod(lambda e: True)})())
    monkeypatch.setattr(v3, "_measure", lambda *a: pytest.fail("a refused picture was measured"))
    out = run(v3, [jpeg(lesion(60, seed=1)), jpeg(lesion(62, seed=2))], [0, 180])
    assert out.reason_codes == ["not_dermoscopy"] and out.refused_image_ids == ["i0", "i1"] and out.risk_score is None and out.images == []


@needs_v3
def test_one_visit_or_one_day_gives_no_score(v3, monkeypatch):
    monkeypatch.setattr(v3, "rejector", type("R", (), {"rejects": staticmethod(lambda e: False)})())
    a, b = jpeg(lesion(60, seed=1)), jpeg(lesion(62, seed=2))
    one = run(v3, [a], [0])
    assert one.risk_score is None and one.risk_category is None and "Baseline" in one.change_summary[0]
    same_day = run(v3, [a, b], [0, 0])
    assert same_day.risk_score is None and same_day.risk_category is None and same_day.referral_flag


@needs_v3
def test_clinical_photos_are_never_given_a_category(v3):
    out = run(v3, [jpeg(lesion(60, seed=1)), jpeg(lesion(62, seed=2))], [0, 180], "clinical_photo")
    assert out.referral_flag and out.risk_category is None and {"out_of_distribution", "not_dermoscopy"} & set(out.reason_codes)


@needs_v3
@pytest.mark.parametrize("ok,missing", [(True, None), (False, "alignment")])
def test_no_difference_map_when_alignment_fails(v3, monkeypatch, ok, missing):
    """The same photo twice, larger the second time, with the alignment accepted and refused."""
    monkeypatch.setattr(v3, "rejector", type("R", (), {"rejects": staticmethod(lambda e: False)})())
    align = followup.align

    def judged(base, follow):
        a = align(base, follow)
        a.ok = ok
        return a
    monkeypatch.setattr(followup, "align", judged)
    out = run(v3, [jpeg(p) for p in growing_photo(1.0, 1.2)], [0, 180])
    assert out.difference_map_missing == missing and (out.difference_map_png_b64 is None) == (out.difference_map_share is None) == (not ok)
    assert ("registration_uncertain" in out.reason_codes) == (not ok)
    drawing = run(v3, [jpeg(lesion(60, seed=1)), jpeg(lesion(75, seed=2, dots=3))], [0, 180])  # no lesion found in it
    assert drawing.difference_map_missing == "outline" and drawing.difference_map_png_b64 is None


@needs_v3
def test_results_match_the_stored_test_scores(v3, monkeypatch):
    """Four two-visit lesions of the parity sample, one per stored outcome where there is one (all 50: training/v3/website_parity.py)."""
    if not IMAGES.exists():
        pytest.skip("ISIC photos not downloaded")
    monkeypatch.setattr(v3, "rejector", type("R", (), {"rejects": staticmethod(lambda e: False)})())
    with open(STORED, newline="", encoding="utf-8") as f:
        stored = [r for r in csv.DictReader(f) if r["visits"] == "2" and r["scored"] == "True"]
    files = {}
    with open(IMAGES, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["used_by_v3"] == "True":
                files.setdefault(r["lesion_id"], []).append((int(float(r["day"])), Path(r["path"])))
    picks = [next(r for r in stored if r["outcome"] == o and r["label"] == y) for o, y in (("specialist", "1"), ("routine", "1"), ("routine", "0"), ("no category", "0"))]
    name = {"routine": "routine_monitoring", "specialist": "specialist_referral", "no category": None}
    for r in picks:
        visits = sorted(files[r["lesion_id"]])
        if not all(p.exists() for _, p in visits):
            pytest.skip("ISIC photos not downloaded")
        out = run(v3, [p.read_bytes() for _, p in visits], [d - visits[0][0] for d, _ in visits])
        assert out.risk_score == pytest.approx(float(r["risk"]), abs=1e-5), r["lesion_id"]
        assert out.risk_category == name[r["outcome"]], r["lesion_id"]
