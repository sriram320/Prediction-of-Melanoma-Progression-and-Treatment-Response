"""Registering the trained model v2 and showing its version. The ml-service answer is stubbed: no weights are needed."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import API, _load_ml_service, auth, staff_login
from tests.helpers import analyse, db_conn, lesion_with_visits, run_worker

NAME, T1, T2 = "melanotrack-longitudinal", 0.1742, 0.3928


def model_folder(root, version="v2"):
    folder = root / NAME / version
    folder.mkdir(parents=True)
    table = {"Sequence model (GRU ensemble)": {"auroc": 0.5, "lo": 0.4, "hi": 0.6, "auprc": 0.5}}
    for name, content in {
        "sequence": {"thresholds": {"t1": T1, "t2": T2}, "licence_note": "Test entry",
                     "metrics_test": {"table": table, "ece": 0.1, "conformal_coverage": 0.9, "test_lesions": 2, "progressed": 1}},
        "classifier": {"metrics_test_int": {"auroc": 0.5, "ece": 0.1}},
        "segmentation": {"metrics_test": {"U-Net + 8-way TTA (automatic)": {"dice_mean": 0.5}}}}.items():
        (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    from app.scripts.register_model import required_files
    for name in required_files(folder):
        (folder / name).touch()  # the weights themselves are never read by the backend


@pytest.fixture
def v2_active(client, monkeypatch, tmp_path):
    """v2 made active the way the start scripts do it; the mock is active again afterwards."""
    from app.scripts import register_model

    model_folder(tmp_path)
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_ADAPTER", "trained")
    monkeypatch.setenv("MODEL_VERSION", "v2")
    asyncio.run(register_model.sync())
    yield
    monkeypatch.setenv("MODEL_ADAPTER", "mock")
    asyncio.run(register_model.sync())


def test_v2_version_is_shown_with_its_thresholds(client, monkeypatch, v2_active):
    from app.services import ml_client

    answer = {"model_name": NAME, "model_version": "v2", "is_mock": False, "risk_score": 0.3, "risk_category": "shortened_interval"}
    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    _, lesion, _ = lesion_with_visits(client, tech, 2)
    analyse(client, tech, lesion["id"])
    run_worker()
    pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
    assert pred["model"] == {"name": NAME, "version": "v2", "is_mock": False, "thresholds": [T1, T2]}
    assert pred["risk_category"] == "shortened_interval" and pred["referral_flag"] is False


def test_an_answer_from_another_version_becomes_a_referral(client, monkeypatch, v2_active):
    from app.services import ml_client

    answer = {"model_name": NAME, "model_version": "0.1.0", "is_mock": False, "risk_score": 0.1, "risk_category": "routine_monitoring"}
    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(lambda request: httpx.Response(200, json=answer)))
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    _, lesion, _ = lesion_with_visits(client, tech, 2)
    analyse(client, tech, lesion["id"])
    run_worker()
    pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
    assert pred["referral_flag"] is True and pred["risk_category"] is None and pred["reason_codes"] == ["model_error"]


def test_both_services_need_the_same_files():
    from app.scripts import register_model

    ml = _load_ml_service()[1]
    assert ml.MODEL_FILES == register_model.MODEL_FILES
    for folder in ("v2", "v3", "0.1.0"):
        assert ml.required_files(folder) == register_model.required_files(folder)
    assert "rejector.json" in register_model.required_files("v2")


def test_missing_weights_force_a_referral_and_say_so_on_the_card_and_the_clinician_pdf(client, ml, monkeypatch, tmp_path, capsys, v2_active):
    """v2 was active, then its weights disappear: the real ml-service, sync, result card and clinician PDF together."""
    from app.scripts import register_model
    from app.services import report_pdf

    adapters = _load_ml_service()[1]
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path / "empty"))
    asyncio.run(register_model.sync())
    asyncio.run(register_model.show())
    text = capsys.readouterr().out
    assert "WARNING: MOCK MODEL - trained weights not found" in text and "* mock 0.1.0 (mock)" in text

    monkeypatch.setattr(report_pdf, "_fonts", lambda: (None, None))  # core font: text stays greppable
    original = report_pdf._ReportPDF.__init__
    monkeypatch.setattr(report_pdf._ReportPDF, "__init__",
                        lambda self, ctx, variant: (original(self, ctx, variant), self.set_compression(False))[0])
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    _, lesion, _ = lesion_with_visits(client, tech, 2)
    analyse(client, tech, lesion["id"])
    adapters.get_adapter.cache_clear()
    try:
        run_worker()
    finally:
        adapters.get_adapter.cache_clear()
    pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
    assert pred["model"] == {"name": "mock", "version": "0.1.0", "is_mock": True, "thresholds": None}
    assert pred["mock_reason"] == "weights_not_found"
    assert pred["referral_flag"] is True and pred["reason_codes"] == ["model_files_missing"]
    assert all(pred[k] is None for k in ("risk_category", "risk_score", "change_score", "uncertainty_score"))
    assert pred["visit_features"] == []
    exp = client.get(f"{API}/predictions/{pred['id']}/explanation", headers=auth(doctor)).json()
    assert exp["saliency_file_id"] is None and exp["difference_map_file_id"] is None and exp["change_summary"] == []
    with db_conn() as conn:  # nothing of the mock's answer is kept, not even in the raw output
        raw = conn.execute("SELECT raw_output FROM predictions WHERE id = %s", (pred["id"],)).fetchone()[0]
    assert raw["risk_score"] is None and raw["risk_category"] is None and raw["images"] == []

    review = {"final_category": "specialist_referral"}
    assert client.post(f"{API}/predictions/{pred['id']}/review", headers=auth(doctor), json=review).json()["code"] == "REASON_REQUIRED"
    client.post(f"{API}/predictions/{pred['id']}/review", headers=auth(doctor), json={**review, "reason": "Reviewed clinically"})
    report = client.post(f"{API}/reports", headers=auth(doctor), json={"lesion_id": lesion["id"]}).json()
    client.patch(f"{API}/reports/{report['id']}", headers=auth(doctor), json={"patient_summary": "Plain.", "recommendation": "Visit."})
    assert client.post(f"{API}/reports/{report['id']}/sign", headers=auth(doctor)).json()["status"] == "signed"
    pdf = client.get(f"{API}/reports/{report['id']}/pdf?variant=clinician", headers=auth(doctor)).content
    assert b"MOCK MODEL - trained weights not found" in pdf and b"MOCK MODEL - NOT FOR CLINICAL USE" in pdf
    assert b"Referred to clinician: trained model files not found" in pdf and b"risk score" not in pdf


def test_a_single_visit_without_weights_is_referred_too():
    from app.schemas.inference import PredictionOutput
    from app.services.inference import apply_safety_wrapper

    model = SimpleNamespace(name="mock", version="0.1.0", is_mock=True)
    answer = dict(model_name="mock", model_version="0.1.0", is_mock=True, risk_score=0.1, risk_category="routine_monitoring")
    for visits in (1, 3):
        r = apply_safety_wrapper(PredictionOutput(**answer, mock_reason="weights_not_found"), None, model=model, visit_count=visits,
                                 confirmed_image_ids=set())
        assert r.referral_flag and r.risk_category is None and r.risk_score is None and r.reason_codes == ["model_files_missing"]
    chosen = apply_safety_wrapper(PredictionOutput(**answer), None, model=model, visit_count=3, confirmed_image_ids=set())
    assert (chosen.referral_flag, chosen.risk_category, chosen.risk_score) == (False, "routine_monitoring", 0.1)


def test_a_mock_chosen_on_purpose_still_gives_a_category_without_the_notice(client, ml):
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    _, lesion, _ = lesion_with_visits(client, tech, 2)
    analyse(client, tech, lesion["id"])
    run_worker()
    pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
    assert pred["model"]["is_mock"] is True and pred["mock_reason"] is None
    assert pred["risk_category"] and pred["risk_score"] is not None and pred["referral_flag"] is False


def test_the_clinician_pdf_names_the_model_and_says_what_the_risk_means(monkeypatch):
    from datetime import date, datetime, timezone

    from app.services import report_pdf

    monkeypatch.setattr(report_pdf, "_fonts", lambda: (None, None))  # core font: text stays greppable
    original = report_pdf._ReportPDF.__init__
    monkeypatch.setattr(report_pdf._ReportPDF, "__init__",
                        lambda self, ctx, variant: (original(self, ctx, variant), self.set_compression(False))[0])
    ctx = report_pdf.ReportContext(
        hospital_name="H", hospital_address=None, report_number="MT-2026-000998", version=1, supersedes_number=None,
        patient_name="Test Patient", mrn="T-2", date_of_birth=date(1980, 1, 1), lesion_label="L1", anatomical_site="unknown",
        final_category="specialist_referral", patient_summary="Plain words.", recommendation="Come back soon.", doctor_notes=None,
        signed_by="Dr. A", signed_by_registration=None, signed_at=datetime.now(timezone.utc), model_name=NAME, model_version="v2",
        is_research=True, ai_category="specialist_referral", risk_score=0.94)
    clinician, patient = report_pdf.render(ctx, "clinician"), report_pdf.render(ctx, "patient")
    assert b"AI model: melanotrack-longitudinal v2" in clinician and b"Risk = simulated progression, not a diagnosis" in clinician
    assert b"RESEARCH MODEL - NOT FOR CLINICAL USE" in clinician and b"RESEARCH MODEL - NOT FOR CLINICAL USE" in patient
    assert b"melanotrack-longitudinal" not in patient and b"Risk =" not in patient  # patients see no AI details


def test_a_picture_that_is_not_dermoscopy_gives_no_result_on_the_card_or_the_pdf(client, monkeypatch, v2_active):
    """Whatever else the answer holds, the backend keeps only the refusal."""
    from app.services import ml_client, report_pdf

    message = "This does not look like a dermoscopy image. It was not analysed. Please have any worrying spot checked by a doctor."
    assert report_pdf.NOT_DERMOSCOPY == message
    answer = {"model_name": NAME, "model_version": "v2", "is_mock": False, "risk_score": 0.1, "risk_category": "routine_monitoring",
              "change_score": 0.1, "uncertainty_score": 0.1, "reason_codes": ["low_image_quality", "not_dermoscopy"],
              "change_summary": ["Stable."], "treatment_response": "pending"}
    refuse = {}

    def reply(request):
        """The ml-service refuses the picture of the chosen visit; an id it made up must be ignored."""
        body = request.read()
        visits = json.JSONDecoder().raw_decode(body[body.index(b'{"lesion_ref"'):].decode("latin-1"))[0]["visits"]
        ids = [visits[refuse["visit"]]["images"][0]["image_id"], "not-an-id", "00000000-0000-0000-0000-000000000000"]
        refuse["date"] = visits[refuse["visit"]]["visit_date"]
        return httpx.Response(200, json={**answer, "refused_image_ids": ids})

    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(reply))
    monkeypatch.setattr(report_pdf, "_fonts", lambda: (None, None))  # core font: text stays greppable
    original = report_pdf._ReportPDF.__init__
    monkeypatch.setattr(report_pdf._ReportPDF, "__init__",
                        lambda self, ctx, variant: (original(self, ctx, variant), self.set_compression(False))[0])
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    for visits, refuse["visit"] in ((1, 0), (3, 1)):
        _, lesion, _ = lesion_with_visits(client, tech, visits)
        analyse(client, tech, lesion["id"])
        run_worker()
        pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
        assert pred["referral_flag"] is True and pred["reason_codes"] == ["not_dermoscopy"]
        assert pred["refused_visit_dates"] == [refuse["date"]]  # only the refused visit is named
        assert all(pred[k] is None for k in ("risk_category", "risk_score", "change_score", "uncertainty_score"))
        exp = client.get(f"{API}/predictions/{pred['id']}/explanation", headers=auth(doctor)).json()
        assert exp["change_summary"] == [] and exp["saliency_file_id"] is None and exp["difference_map_file_id"] is None
        with db_conn() as conn:
            raw = conn.execute("SELECT raw_output FROM predictions WHERE id = %s", (pred["id"],)).fetchone()[0]
        assert raw["risk_score"] is None and raw["risk_category"] is None

    client.post(f"{API}/predictions/{pred['id']}/review", headers=auth(doctor),
                json={"final_category": "specialist_referral", "reason": "Reviewed clinically"})
    report = client.post(f"{API}/reports", headers=auth(doctor), json={"lesion_id": lesion["id"]}).json()
    client.patch(f"{API}/reports/{report['id']}", headers=auth(doctor), json={"patient_summary": "Plain.", "recommendation": "Visit."})
    assert client.post(f"{API}/reports/{report['id']}/sign", headers=auth(doctor)).json()["status"] == "signed"
    pdf = client.get(f"{API}/reports/{report['id']}/pdf?variant=clinician", headers=auth(doctor)).content
    assert b"This does not look like a dermoscopy image" in pdf and b"risk score" not in pdf
    assert b"Refused image" in pdf


def test_the_website_shows_the_agreed_sentence():
    from pathlib import Path

    from app.services import report_pdf

    source = Path(__file__).resolve().parents[2] / "frontend" / "src" / "utils" / "clinical.js"
    if not source.exists():
        pytest.skip("frontend source not in this image")
    assert report_pdf.NOT_DERMOSCOPY in source.read_text(encoding="utf-8")


def test_v3_is_registered_beside_v2_with_its_frozen_cutoffs(tmp_path):
    import shutil
    from pathlib import Path

    from app.scripts.register_model import read_artifacts, required_files

    frozen = Path(__file__).resolve().parents[2] / "training" / "v3" / "frozen.json"
    if not frozen.exists():
        pytest.skip("training folder not in this image")
    folder = tmp_path / NAME / "v3"
    folder.mkdir(parents=True)
    shutil.copy(frozen, folder)
    name, version, metrics, card = read_artifacts(folder)
    assert (name, version) == (NAME, "v3") and metrics["thresholds"] == pytest.approx({"t1": 0.010047599, "t2": 0.010673531})
    assert "prototype" in card and "../v2/rejector.json" in required_files(folder)


def test_a_v3_result_is_explained_as_what_it_is(monkeypatch):
    """v3's risk is a chance of melanoma, not simulated progression, and its cut-offs need four decimals."""
    from datetime import date, datetime, timezone
    from pathlib import Path

    from app.services import report_pdf

    monkeypatch.setattr(report_pdf, "_fonts", lambda: (None, None))  # core font: text stays greppable
    original = report_pdf._ReportPDF.__init__
    monkeypatch.setattr(report_pdf._ReportPDF, "__init__",
                        lambda self, ctx, variant: (original(self, ctx, variant), self.set_compression(False))[0])
    ctx = report_pdf.ReportContext(
        hospital_name="H", hospital_address=None, report_number="MT-2026-000997", version=1, supersedes_number=None,
        patient_name="Test Patient", mrn="T-3", date_of_birth=date(1980, 1, 1), lesion_label="L1", anatomical_site="unknown",
        final_category="routine_monitoring", patient_summary="Plain words.", recommendation="Come back soon.", doctor_notes=None,
        signed_by="Dr. A", signed_by_registration=None, signed_at=datetime.now(timezone.utc), model_name=NAME, model_version="v3",
        is_research=True, ai_category="routine_monitoring", risk_score=0.0054)
    pdf = report_pdf.render(ctx, "clinician")
    assert b"risk score 0.0054" in pdf and b"research prototype" in pdf and b"estimated chance of melanoma" in pdf
    assert b"simulated progression" not in pdf and b"RESEARCH MODEL - NOT FOR CLINICAL USE" in pdf
    source = Path(__file__).resolve().parents[2] / "frontend" / "src" / "utils" / "clinical.js"
    if source.exists():
        assert report_pdf.RISK_MEANING_V3 in source.read_text(encoding="utf-8")


def test_effects_and_reasons_are_shown_with_their_visits_and_hidden_without_a_category(client, monkeypatch, v2_active):
    from app.services import ml_client

    seen = {}

    def reply(request):
        body = request.read()
        seen["visits"] = visits = json.JSONDecoder().raw_decode(body[body.index(b'{"lesion_ref"'):].decode("latin-1"))[0]["visits"]
        effects = [{"kind": "visit", "key": visits[1]["visit_id"], "score_without": 0.1, "category_without": "routine_monitoring"},
                   {"kind": "visit", "key": "made-up", "score_without": 0.1, "category_without": "routine_monitoring"},
                   {"kind": "change", "key": "size", "score_without": 0.2, "category_without": "shortened_interval"}]
        images = [{"image_id": v["images"][0]["image_id"], "mask_confidence": c} for v, c in zip(visits, seen["confidence"])]
        return httpx.Response(200, json={"model_name": NAME, "model_version": "v2", "is_mock": False, "risk_score": 0.9, "images": images,
                                         "risk_category": "specialist_referral", "score_effects": effects})

    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(reply))
    tech, doctor = staff_login(client, "tech@demo.example"), staff_login(client, "doctor@demo.example")
    for seen["confidence"] in ([0.95, 0.95, 0.95], [0.95, 0.95, 0.5]):
        _, lesion, _ = lesion_with_visits(client, tech, 3)
        analyse(client, tech, lesion["id"])
        run_worker()
        pred = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["latest_prediction"]
        dates = [v["visit_date"] for v in seen["visits"]]
        if seen["confidence"][2] > 0.85:
            assert pred["risk_category"] == "specialist_referral" and pred["reason_visit_dates"] == {}
            assert [(e["kind"], e["key"] if e["kind"] == "change" else e["visit_date"], e["score_without"]) for e in pred["score_effects"]] == [
                ("visit", dates[1], 0.1), ("change", "size", 0.2)]
        else:  # the backend withholds the category for an uncertain outline: say which visit, explain no score
            assert pred["risk_category"] is None and pred["score_effects"] == []
            assert pred["reason_visit_dates"] == {"segmentation_low_confidence": [dates[2]]}
