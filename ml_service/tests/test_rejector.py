"""The "not a dermoscopy image" rejector: it runs before the analysis, on every picture, and stops it."""
import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
from app import adapters  # noqa: E402
from app.adapters.longitudinal import LongitudinalAdapter  # noqa: E402
from app.contract import LesionSequenceInput  # noqa: E402
from app.longitudinal import rejector  # noqa: E402

from .test_mock import lesion  # noqa: E402

V2 = Path(__file__).resolve().parent.parent / "models" / "melanotrack-longitudinal" / "v2"
needs_v2 = pytest.mark.skipif(not all((V2 / f).exists() for f in ("sequence.onnx", rejector.FILE)), reason="trained weights not installed")


def predict(adapter, pictures, modalities=None):
    """One visit per picture."""
    visits, images = [], {}
    for k, arr in enumerate(pictures):
        images[f"i{k}"] = arr
        visits.append({"visit_id": f"v{k}", "visit_date": date(2025, 1, 10) + timedelta(days=180 * k), "days_since_baseline": 180 * k,
                       "images": [{"image_id": f"i{k}", "modality": (modalities or ["dermoscopic"] * len(pictures))[k],
                                   "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}]})
    return adapter.predict(LesionSequenceInput(lesion_ref="T", visits=visits, clinical={}), images)


class Analysed(Exception):
    """Raised when a picture gets past the rejector."""


@pytest.fixture
def stub():
    """An adapter without weights. A picture's first pixel is its embedding; values above 100 are refused."""
    seen = []

    class Vision:
        def encode(self, rgb, views=8):
            seen.append(int(rgb[0, 0, 0]))
            return None, np.full((8, 1), float(rgb[0, 0, 0])), None

        def analyse(self, rgb, views=8, encoded=None):
            assert encoded is not None  # the classifier is not run twice
            raise Analysed

    a = LongitudinalAdapter()
    a.version, a.vision, a.seen = "v2", Vision(), seen
    a.rejector = type("R", (), {"rejects": staticmethod(lambda e: e[0] > 100)})()
    from collections import OrderedDict
    from threading import Lock
    a._cache, a._lock = OrderedDict(), Lock()
    return a


def picture(value):
    return np.full((8, 8, 3), value, np.uint8)


@pytest.mark.parametrize("values,refused", [([200], ["i0"]), ([200, 10], ["i0"]), ([10, 200], ["i1"]), ([200, 10, 200], ["i0", "i2"])])
def test_one_refused_picture_stops_the_whole_analysis_and_every_refused_one_is_named(stub, values, refused):
    out = predict(stub, [picture(v) for v in values])  # Analysed would be raised if anything were outlined or scored
    assert out.referral_flag and out.reason_codes == ["not_dermoscopy"] and out.refused_image_ids == refused
    assert (out.risk_score, out.risk_category, out.change_score, out.uncertainty_score) == (None,) * 4
    assert out.images == [] and out.visits == [] and out.saliency_png_b64 is None and out.difference_map_png_b64 is None


def test_a_picture_labelled_clinical_is_checked_too(stub):
    assert predict(stub, [picture(10), picture(200)], ["dermoscopic", "clinical_photo"]).reason_codes == ["not_dermoscopy"]


@needs_v2
def test_clinical_pictures_are_outlined_and_aligned_so_they_must_stay_checked():
    """If this fails because clinical pictures are no longer used, the rejector may skip them."""
    import io

    from PIL import Image
    a = LongitudinalAdapter()
    a.load(V2)
    a.rejector = None  # look at what happens to pictures that get past it
    rgb = [p if isinstance(p, np.ndarray) else np.asarray(Image.open(io.BytesIO(p)).convert("RGB")) for p in (lesion(60, seed=1), lesion(62, seed=2))]
    out = predict(a, rgb, ["dermoscopic", "clinical_photo"])
    assert out.images[1].image_id == "i1" and out.images[1].registration_transform is not None


def test_accepted_pictures_go_on_to_the_analysis_after_all_were_checked(stub):
    with pytest.raises(Analysed):
        predict(stub, [picture(10), picture(20)])
    assert stub.seen == [10, 20]


def test_a_changed_model_file_is_not_loaded(tmp_path):
    (tmp_path / rejector.FILE).write_text('{"mean": [0], "scale": [1], "coef": [0], "intercept": -9}')
    with pytest.raises(RuntimeError, match="checksum"):
        rejector.Rejector(tmp_path)


def test_the_cutoff_itself_is_accepted_and_a_broken_score_is_refused(monkeypatch):
    r = object.__new__(rejector.Rejector)
    for score, refused in ((rejector.CUTOFF, False), (np.nextafter(rejector.CUTOFF, 1), True), (0.0, False), (float("nan"), True)):
        monkeypatch.setattr(rejector.Rejector, "score", lambda self, e, s=score: s)
        assert r.rejects(None) is refused


def test_v2_without_the_rejector_file_refers_everything_and_the_first_version_does_not_need_it(monkeypatch, tmp_path):
    folder = tmp_path / adapters.TRAINED_MODEL / "v2"
    folder.mkdir(parents=True)
    for f in adapters.MODEL_FILES:
        (folder / f).touch()
    monkeypatch.delenv("MODEL_DIR", raising=False)
    for k, v in {"MODELS_ROOT": str(tmp_path), "MODEL_ADAPTER": "trained", "MODEL_VERSION": "v2"}.items():
        monkeypatch.setenv(k, v)
    adapters.get_adapter.cache_clear()
    try:
        assert adapters.get_adapter().mock_reason == "weights_not_found"  # the backend refers every such answer
    finally:
        adapters.get_adapter.cache_clear()
    assert rejector.FILE in adapters.required_files(folder)
    assert rejector.FILE not in adapters.required_files(tmp_path / "0.1.0")


@needs_v2
def test_the_real_rejector_accepts_a_dermoscopy_like_drawing_and_reuses_the_embedding():
    a = LongitudinalAdapter()
    a.load(V2)
    rgb = lesion(60, seed=1)
    if not isinstance(rgb, np.ndarray):
        import io

        from PIL import Image
        rgb = np.asarray(Image.open(io.BytesIO(rgb)).convert("RGB"))
    encoded = a.vision.encode(rgb)
    plain, reused = a.vision.analyse(rgb), a.vision.analyse(rgb, encoded=encoded)
    np.testing.assert_array_equal(plain.embedding, reused.embedding)
    np.testing.assert_array_equal(plain.mask, reused.mask)
    assert 0 <= a.rejector.score(plain.embedding) <= 1
