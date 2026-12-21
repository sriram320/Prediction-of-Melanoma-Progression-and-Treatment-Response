"""Treatment-response estimate and change flags (research add-ons). No weights needed."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from melanotrack_addons.change_flags import ChangeFlags, change_vector, fit_thresholds
from melanotrack_addons.treatment import (FEATURES, TreatmentModel, fit_logistic, fit_ridge, treatment_features,
                                        visits_for_treatment)

REPO = Path(__file__).resolve().parents[2]


def course(changes, weeks=(0, 3, 6, 9, 12), redness=10.0):
    return [dict(weeks=w, max_diameter=100 * (1 + c), redness=redness, dark_frac=0.3, blue_gray_frac=0.05)
            for w, c in zip(weeks, changes)]


def model(p_logit=0.0, fav=0.7, per=0.3):
    k = len(FEATURES)
    return TreatmentModel({"features": list(FEATURES), "mean": [0.0] * k, "std": [1.0] * k,
                           "logistic": {"coef": [0.0] * k, "intercept": p_logit},
                           "thresholds": {"favourable": fav, "persistent": per}})


# ------------------------------------------------------------------ treatment
def test_features_use_last_visit_before_start_as_baseline():
    v = [dict(weeks=-4, max_diameter=80, redness=9, dark_frac=0.3, blue_gray_frac=0.0), *course([0, -0.2, -0.4], (0, 3, 6))]
    f = treatment_features(v, "immunotherapy")
    assert f["size_change"] == pytest.approx(-0.4)
    assert f["nadir_change"] == pytest.approx(-0.4) and f["from_nadir"] == pytest.approx(0.0)
    assert f["therapy_immunotherapy"] == 1.0 and f["therapy_targeted_therapy"] == 0.0
    assert treatment_features(course([0], (3,)), "immunotherapy") is None  # no baseline before the start


def test_without_model_file_everything_stays_pending(tmp_path):
    m = TreatmentModel.load(tmp_path / "treatment.json")
    assert m.estimate(course([0, 0.5, 1.0, 1.5]), "targeted_therapy").response == "pending"  # not even the rule


def test_pending_cases():
    m = model(5.0)
    assert m.estimate(course([0, -0.5]), "excision").response == "pending"
    assert m.estimate(course([0, -0.5], (0, 2)), "immunotherapy").reason == "too_early"


def test_progression_from_nadir_and_pseudo_progression_window():
    m = model(5.0)
    grows = course([0, -0.4, -0.3, 0.0], (0, 3, 6, 9))  # +67 % from the smallest size
    assert m.estimate(grows, "targeted_therapy").response == "progression"
    assert m.estimate(grows, "immunotherapy").reason == "possible_pseudo_progression"
    late = course([0, -0.4, -0.3, 0.0], (0, 6, 10, 14))
    assert m.estimate(late, "immunotherapy").response == "progression"


def test_thresholds_decide_category():
    v = course([0, -0.1, -0.2])
    assert model(3.0).estimate(v, "immunotherapy").response == "favourable"
    assert model(-3.0).estimate(v, "immunotherapy").response == "persistent"
    assert model(0.0).estimate(v, "immunotherapy").response == "pending"


def test_logistic_and_ridge_recover_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    y = (x[:, 0] - x[:, 1] + rng.normal(0, 0.3, 400) > 0).astype(float)
    coef, _ = fit_logistic(x, y, c=10)
    assert coef[0] > 1 and coef[1] < -1 and abs(coef[2]) < 0.5
    w, b = fit_ridge(x, 2 * x[:, 0] + 1, alpha=1e-6)
    assert w[0] == pytest.approx(2, abs=1e-3) and b == pytest.approx(1, abs=1e-3)


def test_visits_for_treatment_skips_unmeasured():
    f = dict(max_diameter=50.0, da_skin=3.0, dark_frac=0.2, blue_gray_frac=0.1)
    out = visits_for_treatment([date(2026, 1, 1), date(2026, 1, 22)], [f, None], date(2026, 1, 1))
    assert len(out) == 1 and out[0]["weeks"] == 0 and out[0]["redness"] == 3.0


def test_synthetic_cohort_trains():
    pytest.importorskip("pandas")
    sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "treatment"))
    from simulate_cohort import simulate
    from train_treatment import fit, predict, samples

    s = samples(simulate(seed=1))
    assert s.patient.nunique() == 160 and set(s.assess) <= {3, 6, 9, 12, 16, 20}
    meta = fit(s)
    p, _ = predict(meta, s[s.assess == 6])
    y = s[s.assess == 6].response.to_numpy()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


# ------------------------------------------------------------------ change flags
BASE = dict(eq_diameter=50.0, asymmetry=0.1, radial_cv=0.1, n_colours=2, blue_gray_frac=0.0, dark_frac=0.1)


def test_change_vector_and_flags():
    later = {**BASE, "eq_diameter": 60.0, "n_colours": 3, "blue_gray_frac": 0.2}
    c = change_vector(BASE, later, 12)
    assert c["enlargement"] == pytest.approx(np.log(1.2)) and c["new_colour"] == 1
    flags = ChangeFlags({"enlargement": 0.1, "new_colour": 0.5, "blue_grey_area": 0.05, "darkening": 0.05})
    r = flags.evaluate([BASE, None, later], [0, 100, 365])
    assert r.flags == ["enlargement", "new_colour", "blue_grey_area"]
    assert all(s.endswith(".") for s in r.sentences)


def test_no_flags_without_thresholds_or_second_visit(tmp_path):
    assert ChangeFlags.load(tmp_path / "missing.json").evaluate([BASE, BASE], [0, 90]).flags == []
    assert ChangeFlags({"enlargement": 0.0}).evaluate([BASE, None], [0, 90]).flags == []


def test_fit_thresholds_quantile():
    rng = np.random.default_rng(0)
    benign = [change_vector(BASE, {**BASE, "eq_diameter": 50 * np.exp(rng.normal(0, 0.05))}, 12) for _ in range(1000)]
    thr = fit_thresholds(benign, 0.95)
    assert thr["enlargement"] == pytest.approx(0.05 * 1.645, abs=0.01)
    assert thr["new_colour"] == 0.5  # never below one new colour


# ------------------------------------------------------------------ lesion-centred alignment (real follow-up)
def _blob_image(angle=0.0, mirror=False, zoom=1.0, seed=0):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(seed)
    img = np.full((400, 400, 3), (200, 160, 140), np.uint8)
    mask = np.zeros((400, 400), np.uint8)
    cv2.ellipse(mask, (200, 200), (90, 45), 0, 0, 360, 1, -1)
    img[mask > 0] = (120, 80, 60)
    for _ in range(25):  # internal structure the aligner can lock on to
        x, y = rng.integers(130, 270), rng.integers(170, 230)
        if mask[y, x]:
            cv2.circle(img, (int(x), int(y)), 5, (60, 35, 25), -1)
    m = cv2.getRotationMatrix2D((200, 200), angle, zoom)
    img = cv2.warpAffine(img, m, (400, 400), borderValue=(200, 160, 140))
    mask = cv2.warpAffine(mask, m, (400, 400), flags=cv2.INTER_NEAREST)
    if mirror:
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
    return img, mask


@pytest.mark.parametrize("angle,mirror,zoom", [(0, False, 1.0), (35, False, 1.3), (120, True, 0.8)])
def test_lesion_alignment_recovers_rotation_mirror_and_zoom(angle, mirror, zoom):
    from real_followup.align import align, crop_lesion, structure_change

    base = crop_lesion(*_blob_image())
    follow = crop_lesion(*_blob_image(angle, mirror, zoom))
    a = align(base, follow)
    assert a.ok and a.ncc > 0.8
    assert structure_change(base, follow, a)["outline_iou"] > 0.8
