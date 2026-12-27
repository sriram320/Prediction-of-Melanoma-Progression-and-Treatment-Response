"""The trained model's inference code. The first part needs no weights; the second runs the real model and is skipped
when ml_service/models/melanotrack-longitudinal/0.1.0/ is not installed (weights are never committed)."""
import base64
import hashlib
import io
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
from app.contract import LesionSequenceInput  # noqa: E402
from app.longitudinal import tokens  # noqa: E402
from app.longitudinal.decision import conformal_outcomes, gate  # noqa: E402
from app.longitudinal.explain import ciede2000, difference_map  # noqa: E402
from app.longitudinal.features import describe  # noqa: E402
from app.longitudinal.vision import to_frame  # noqa: E402

from .test_mock import lesion  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "melanotrack-longitudinal" / "0.1.0"
needs_model = pytest.mark.skipif(not (MODEL_DIR / "sequence.onnx").exists(), reason="trained weights not installed")

# describe() on the picture below with the team's original code and scikit-image 0.24 (computed in Linux)
REFERENCE = {
    "area": 2065.0, "eq_diameter": 51.276112, "max_diameter": 59.033889, "perimeter": 175.195958, "asym_major": 0.028571,
    "asym_minor": 0.120581, "asymmetry": 0.074576, "compactness": 1.182819, "fractal_dim": 0.966321, "radial_cv": 0.133293,
    "border_sharpness": 9.644566, "solidity": 1.017743, "convexity": 0.946404, "eccentricity": 0.680098, "L_mean": 28.492547,
    "a_mean": 11.022022, "b_mean": 15.177677, "L_std": 3.467396, "dL_skin": -40.089893, "da_skin": -1.645248,
    "db_skin": -0.318612, "dE_skin": 40.124903, "colour_heterogeneity": 11.067156, "n_colours": 2.0, "blue_gray_frac": 0.0,
    "dark_frac": 0.515254, "lbp_entropy": 1.8796, "glcm_contrast": 0.2604, "glcm_homogeneity": 0.8698, "glcm_energy": 0.379548,
    "glcm_correlation": 0.895698}

META = {"temperature": 1.0, "change_temperature": 1.0, "thresholds": {"t1": 0.2, "t2": 0.7}, "conformal": {"q_hat": 0.6},
        "tau_mi": 0.1}


def decide(logits, reasons=(), **meta):
    logits = np.array(logits, float)
    return gate(logits, logits, np.full((len(logits), 3), 1 / 3), {**META, **meta}, reasons)


def test_measurements_match_the_original_code():
    yy, xx = np.mgrid[:120, :120]
    mask = ((yy - 58) / 30) ** 2 + ((xx - 62) / 22) ** 2 < 1 + .2 * np.sin(3 * np.arctan2(yy - 58, xx - 62))
    img = np.stack([np.where(mask, 90 + 20 * np.sin(xx / 3), 200 + 8 * np.cos(yy / 5)),
                    np.where(mask, 60 + 15 * np.cos(yy / 4), 160 + 6 * np.sin(xx / 7)),
                    np.where(mask, 45 + 10 * np.sin((xx + yy) / 5), 140 + 5 * np.cos(xx / 6))], -1).astype(np.uint8)
    got = describe(img, mask)
    assert got == pytest.approx(REFERENCE, abs=2e-6)


@pytest.mark.parametrize("a,b,expected", [  # published pairs, Sharma et al. (2005)
    ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, 2.5, 0), (73, 25, -18), 27.1492),
    ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195), ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377)])
def test_ciede2000(a, b, expected):
    assert float(ciede2000(np.array(a), np.array(b))) == pytest.approx(expected, abs=1e-4)


def test_gate_gives_a_category_only_without_reasons():
    assert decide([-3] * 5).category == "routine_monitoring"
    assert decide([-0.5] * 5).category == "shortened_interval"
    assert decide([4] * 5).category == "specialist_referral"
    flagged = decide([-3] * 5, ["low_image_quality"])
    assert flagged.category is None and flagged.reasons == ["low_image_quality"]


def test_gate_withholds_ambiguous_and_disputed_results():
    both = decide([0.1] * 5)  # neither outcome can be excluded
    assert both.category is None and "ambiguous_prediction" in both.reasons and len(both.conformal_set) == 2
    none = decide([0.1] * 5, conformal={"q_hat": 0.1})  # neither outcome is likely enough
    assert none.category is None and none.conformal_set == []
    split = decide([-6, -6, -6, 6, -6])
    assert split.category is None and "model_disagreement" in split.reasons


PER_CLASS = {"q_hat": 0.385136, "quantiles": {"stable": 0.297783, "progressed": 0.808792}}  # model v2


@pytest.mark.parametrize("risk,expected", [
    (0.05, ["stable"]), (0.19, ["stable"]),        # progressed: 1 - risk is above 0.8088
    (0.20, ["stable", "progressed"]), (0.29, ["stable", "progressed"]),
    (0.30, ["progressed"]), (0.98, ["progressed"])])  # stable: risk is above 0.2978
def test_class_conditional_set(risk, expected):
    assert conformal_outcomes(risk, PER_CLASS) == expected


def test_class_conditional_set_can_be_empty_and_marginal_sets_are_unchanged():
    assert conformal_outcomes(0.5, {"quantiles": {"stable": 0.3, "progressed": 0.4}}) == []
    marginal = {"q_hat": 0.355438}  # model 0.1.0: one quantile for both outcomes
    assert [conformal_outcomes(r, marginal) for r in (0.35, 0.36, 0.64, 0.65)] == [["stable"], [], [], ["progressed"]]


def test_gate_uses_the_class_conditional_set():
    def at(risk, quantiles=PER_CLASS):
        return decide([np.log(risk / (1 - risk))] * 5, thresholds={"t1": 0.174186, "t2": 0.392830}, conformal=quantiles)
    assert [at(r).category for r in (0.1, 0.18, 0.35, 0.9)] == ["routine_monitoring", "shortened_interval", "shortened_interval",
                                                               "specialist_referral"]
    for d in (at(0.25), at(0.5, {"quantiles": {"stable": 0.3, "progressed": 0.4}})):  # both outcomes, and neither
        assert len(d.conformal_set) != 1 and d.category is None and d.reasons == ["ambiguous_prediction"]


def test_version_setting_picks_the_model_folder(monkeypatch, tmp_path):
    from app import adapters

    for k in ("MODEL_DIR", "MODEL_VERSION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path))
    trained = tmp_path / adapters.TRAINED_MODEL
    assert adapters.model_dir("trained") == trained / "v2"
    for value, folder in (("v2", "v2"), ("v0.1.0", "0.1.0"), ("0.1.0", "0.1.0")):
        monkeypatch.setenv("MODEL_VERSION", value)
        assert adapters.model_dir("trained") == trained / folder
    assert adapters.model_dir("mock") == tmp_path / "mock" / "0.1.0"  # the mock ignores MODEL_VERSION

def test_tokens_ignore_absolute_size_but_see_growth():
    rng = np.random.default_rng(0)
    emb, feats = rng.normal(size=(3, 256)), rng.uniform(1, 5, (3, 29))
    pca = (np.zeros(256), np.eye(256)[:tokens.EMB_PCA])
    a = tokens.raw_tokens(emb, np.zeros(3), feats, [0, 3, 9], *pca)
    bigger = feats.copy()
    bigger[:, tokens.IS_SIZE] *= 4  # the same lesion photographed larger in every visit
    assert a.shape == (3, tokens.TOKEN_DIM)
    np.testing.assert_allclose(a, tokens.raw_tokens(emb, np.zeros(3), bigger, [0, 3, 9], *pca), atol=1e-5)
    bigger[2, tokens.IS_SIZE] *= 1.5
    assert np.abs(a[2] - tokens.raw_tokens(emb, np.zeros(3), bigger, [0, 3, 9], *pca)[2]).max() > 0.3
    assert tokens.select_visits(9) == [0, 4, 5, 6, 7, 8]


def test_frame_keeps_the_aspect_ratio():
    frame, m = to_frame(np.full((400, 800, 3), 200, np.uint8))
    assert frame.shape == (300, 300, 3) and frame[10].max() == 0 and frame[150].min() == 200
    np.testing.assert_allclose(m @ [400, 200, 1], [150, 150])


# ------------------------------------------------------------------ with the trained weights
@pytest.fixture(scope="module")
def adapter():
    from app.adapters.longitudinal import LongitudinalAdapter

    a = LongitudinalAdapter()
    a.load(MODEL_DIR)
    return a


def run(adapter, pictures, *, modality="dermoscopic", days=150):
    start, visits, images = date(2025, 1, 10), [], {}
    for k, p in enumerate(pictures):
        arr = p if isinstance(p, np.ndarray) else np.asarray(Image.open(io.BytesIO(p)).convert("RGB"))
        images[f"i{k}"] = arr
        visits.append({"visit_id": f"v{k}", "visit_date": start + timedelta(days=k * days), "days_since_baseline": k * days,
                       "images": [{"image_id": f"i{k}", "modality": modality, "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}]})
    return adapter.predict(LesionSequenceInput(lesion_ref="T", visits=visits, clinical={}), images)


def unusual_pictures():
    """Notebook 02's 39 pictures that are clearly not dermoscopy: noise, flat colours, stripes, a gradient."""
    r, n = np.random.default_rng(0), 300
    yy, xx = np.mgrid[:n, :n]
    out = [r.integers(0, 256, (n, n, 3), dtype=np.uint8) for _ in range(16)]
    out += [np.full((n, n, 3), r.integers(0, 256, 3), np.uint8) for _ in range(16)]
    out += [np.stack([((xx // w) % 2) * 255] * 3, -1).astype(np.uint8) for w in (4, 8, 16, 32, 64, 128)]
    return out + [np.stack([xx * 255 // n, yy * 255 // n, np.full_like(xx, 128)], -1).astype(np.uint8)]


def growing_photo(*scales):
    """A real public ISIC photo (training/sequence/fetch_images.py) whose lesion is enlarged by each scale."""
    import cv2
    path = MODEL_DIR.parents[3] / "training" / "data" / "sequence" / "images" / "ISIC_0000013.jpg"
    if not path.exists():
        pytest.skip("ISIC photos not downloaded")
    img = np.asarray(Image.open(path).convert("RGB"))
    img = cv2.resize(img, (640, round(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dy, dx = yy - h / 2, xx - w / 2
    near = np.clip(2 - 2 * np.hypot(dx / (w / 2), dy / (h / 2)), 0, 1)  # 1 around the centre, 0 at the photo's edge
    return [cv2.remap(img, w / 2 + dx / (1 + (s - 1) * near), h / 2 + dy / (1 + (s - 1) * near), cv2.INTER_LINEAR)
            for s in scales]


def two_photos(spot=False, light=(1, 1, 1), angle=0.0, side=400, radius=70):
    """The same drawn lesion twice; the second is optionally turned, lit differently and has a new dark spot."""
    import cv2
    yy, xx = np.mgrid[:side, :side]
    out = []
    for later in (False, True):
        rgb = np.full((side, side, 3), (215, 170, 150), np.float32)
        mask = np.hypot(xx - side / 2, (yy - side / 2) * 1.2) < radius
        rgb[mask] = (140, 90, 70)
        if later and spot:
            rgb[np.hypot(xx - side / 2 - 25, yy - side / 2) < 15] = (45, 38, 40)
        if later:
            rgb = 255 * (np.clip(rgb / 255, 0, 1) ** 2.2 * light) ** (1 / 2.2)  # another lamp: a factor per colour channel
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        turn = np.eye(3)
        if later:
            turn[:2] = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1)
        out.append((cv2.warpAffine(rgb, turn[:2], (side, side), borderMode=cv2.BORDER_REPLICATE),
                    cv2.warpAffine(mask.astype(np.uint8), turn[:2], (side, side), flags=cv2.INTER_NEAREST), np.linalg.inv(turn)))
    return out


def the_map(**kw):
    (a, am, _), (b, bm, to_first) = two_photos(**kw)
    return difference_map(a, am, b, bm, to_first)


def test_difference_map_marks_a_new_spot_and_nothing_else():
    picture, share = the_map(spot=True, angle=30)
    assert picture.shape == (480, 976, 3)
    yellow = np.argwhere((picture[:, :480] == (255, 214, 0)).all(-1))
    k = 480 / (1.5 * 140)  # panel pixels per photo pixel
    assert np.allclose(yellow.mean(0), (240, 240 + 25 * k), atol=6)  # where the spot is, although the photo was turned
    assert np.ptp(yellow[:, 0]) == pytest.approx(30 * k, abs=14)
    assert np.array_equal(yellow, np.argwhere((picture[:, 496:] == (255, 214, 0)).all(-1)))  # the same place in both photos
    assert 0.02 < share < 0.12


def test_difference_map_ignores_light_and_rotation_and_shows_the_real_photos():
    for kw in ({}, {"angle": 40}, {"light": (0.6, 0.6, 0.6)}, {"light": (0.6, 1.1, 0.8), "angle": -15}):
        picture, share = the_map(**kw)
        assert share == 0, kw
        assert not (picture == (255, 214, 0)).all(-1).any()
    assert tuple(the_map()[0][240, 240]) == (140, 90, 70)


def test_difference_map_still_compares_a_lesion_that_turned_black():
    (a, m, _), (b, _, eye) = two_photos()
    b[m > 0] = 15
    picture, share = difference_map(a, m, b, m, eye)
    assert share > 0.8


def test_no_difference_map_without_skin_around_the_lesion():
    assert the_map(radius=400) == (None, 0.0)


def check_map(out):
    """A map or a reason, never both; never a map when the pair could not be aligned."""
    assert (out.difference_map_png_b64 is None) == (out.difference_map_share is None) == (out.difference_map_missing is not None)
    return out.difference_map_missing


@needs_model
def test_no_difference_map_when_alignment_fails(adapter, monkeypatch):
    pictures = growing_photo(1.0, 1.2)
    before = run(adapter, pictures)
    assert check_map(before) is None
    align = tokens.align
    monkeypatch.setattr(tokens, "align", lambda *a: (align(*a)[0], False, 0.1))
    after = run(adapter, pictures)
    assert check_map(after) == "alignment" and "registration_uncertain" in after.reason_codes


@needs_model
def test_drawing_of_a_lesion_is_referred(adapter):
    out = run(adapter, [lesion(60, seed=1), lesion(75, seed=2, dots=3)])
    assert out.referral_flag and out.risk_score is None and out.risk_category is None
    assert "segmentation_low_confidence" in out.reason_codes


@needs_model
def test_real_model_output_is_complete(adapter):
    pictures = growing_photo(1.0, 1.15, 1.3)
    out = run(adapter, pictures)
    assert not out.is_mock and (out.model_name, out.model_version) == ("melanotrack-longitudinal", "0.1.0")
    assert out.risk_score is not None and 0 <= out.risk_score <= 1
    assert bool(out.reason_codes) == out.referral_flag == (out.risk_category is None)
    assert sum(out.attention_weights.values()) == pytest.approx(1, abs=0.01)
    areas = [v.features["area_relative_to_baseline"] for v in out.visits]
    assert areas[0] == 1 and areas[2] > areas[1] > 1.05
    for png in (out.difference_map_png_b64, out.saliency_png_b64):
        assert Image.open(io.BytesIO(base64.b64decode(png))).format == "PNG"
    assert Image.open(io.BytesIO(base64.b64decode(out.images[0].mask_png_b64))).size == pictures[0].shape[1::-1]


@needs_model
def test_real_model_is_deterministic_and_baseline_has_no_score(adapter):
    pictures = growing_photo(1.0, 1.2)
    assert run(adapter, pictures).model_dump() == run(adapter, pictures).model_dump()
    one = run(adapter, pictures[:1])
    assert one.risk_score is None and one.risk_category is None and "Baseline" in one.change_summary[0]


@needs_model
def test_every_unusual_picture_ends_in_referral(adapter):
    """The embedding distance alone misses these (0 of 39), so the other checks must catch every one."""
    missed = []
    for k, p in enumerate(unusual_pictures()):
        for pictures in ([p], [p, p]):
            out = run(adapter, pictures)
            low = any(i.mask_confidence < 0.85 for i in out.images)  # the backend refers these (tau_seg)
            if not (out.referral_flag or low) or (out.risk_category is not None and not low):
                missed.append((k, len(pictures)))
    assert not missed


@needs_model
def test_clinical_photos_are_referred(adapter):
    out = run(adapter, [lesion(60, seed=1), lesion(62, seed=2)], modality="clinical_photo")
    assert out.referral_flag and "out_of_distribution" in out.reason_codes and out.risk_category is None


@pytest.mark.parametrize("version,folder,quantiles", [("v2", "v2", {"stable": 0.2978, "progressed": 0.8088}), ("v0.1.0", "0.1.0", None)])
def test_both_trained_versions_load_and_report_their_version(monkeypatch, version, folder, quantiles):
    from app import adapters

    if not (MODEL_DIR.parent / folder / "sequence.onnx").exists():
        pytest.skip(f"weights of {version} not installed")
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODELS_ROOT", str(MODEL_DIR.parents[1]))
    monkeypatch.setenv("MODEL_ADAPTER", "trained")
    monkeypatch.setenv("MODEL_VERSION", version)
    adapters.get_adapter.cache_clear()
    try:
        a = adapters.get_adapter()
    finally:
        adapters.get_adapter.cache_clear()
    assert a.health() == {"model_name": "melanotrack-longitudinal", "model_version": folder, "is_mock": False, "device": "cpu"}
    got = a.sequence.meta["conformal"].get("quantiles")
    assert got == (quantiles and pytest.approx(quantiles, abs=5e-5))
    out = run(a, growing_photo(1.0, 1.3))
    assert (out.model_name, out.model_version, out.is_mock) == ("melanotrack-longitudinal", folder, False)
