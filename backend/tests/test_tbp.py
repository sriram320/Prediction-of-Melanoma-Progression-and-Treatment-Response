"""O2: the 3D body scan page's API. The ml-service answer is stubbed; its own tests check the scores."""
import json

import httpx
import pytest

from tests.conftest import API, auth, patient_login, staff_login
from tests.helpers import db_conn

COLUMNS = ["tbp_lv_A", "age_approx", "sex"]
INFO = {"installed": True, "model_name": "melanotrack-3d-tbp", "model_version": "v1", "cutoff": 0.168, "columns": COLUMNS, "max_lesions": 3}


@pytest.fixture
def service(monkeypatch):
    from app.services import ml_client

    seen = {"info": dict(INFO), "calls": []}

    def reply(request):
        if request.url.path == "/tbp/info":
            return httpx.Response(200, json=seen["info"])
        rows = json.loads(request.content)["rows"]
        seen["calls"].append(rows)
        if "answer" in seen:
            return seen["answer"]
        lesions = [dict(score=None if r["tbp_lv_A"] == "" else 0.4, flagged=None if r["tbp_lv_A"] == "" else True, effects=[], outside_training=[], head_neck=False,
                        errors=["tbp_lv_A is missing"] if r["tbp_lv_A"] == "" else []) for r in rows]
        return httpx.Response(200, json=dict(model_name="melanotrack-3d-tbp", model_version="v1", cutoff=0.168, lesions=lesions))

    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(reply))
    return seen


def send(client, token, text):
    data = text if isinstance(text, bytes) else text.encode()
    return client.post(f"{API}/tbp/score", headers=auth(token), files={"file": ("x.csv", data, "text/csv")})


def counts():
    with db_conn() as conn:
        return {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("predictions", "explanations", "inference_jobs", "stored_files")}


def test_scores_come_back_with_labels_and_nothing_is_stored(client, service):
    doctor, before = staff_login(client, "doctor@demo.example"), counts()
    r = send(client, doctor, "\ufefflesion,patient_name,tbp_lv_A,age_approx,sex,iddx_full\nOne,Secret Name,1.5,60,male,Malignant\n,Secret Name,,,,\n")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [(x["label"], x["score"], x["flagged"]) for x in body["lesions"]] == [("One", 0.4, True), ("Row 2", None, None)]
    assert service["calls"] == [[{"tbp_lv_A": "1.5", "age_approx": "60", "sex": "male"}, {"tbp_lv_A": "", "age_approx": "", "sex": ""}]]  # no name, no diagnosis
    assert counts() == before
    with db_conn() as conn:
        details = conn.execute("SELECT details FROM audit_log WHERE action = 'tbp.score' ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert details == {"model": "melanotrack-3d-tbp v1", "lesions": 2, "scored": 1}


@pytest.mark.parametrize("text,code", [("", "NO"), ("tbp_lv_A,sex\n1,male\n", "COLUMNS_MISSING"), ("tbp_lv_A,age_approx,sex\n", "NO_ROWS"),
                                       ("tbp_lv_A,age_approx,sex,sex\n1,2,male,male\n", "COLUMNS_REPEATED"), ("tbp_lv_A,age_approx,sex\n" + "1,2,male\n" * 4, "TOO_MANY_ROWS"),
                                       (b"\x89PNG\r\n\x1a\n\xff\xfe\x00", "NOT_A_CSV"), (b"a" * 1_000_001, "FILE_TOO_LARGE")],
                         ids=["empty", "column missing", "no rows", "column twice", "too many rows", "not text", "too large"])
def test_wrong_files_are_refused(client, service, text, code):
    r = send(client, staff_login(client, "doctor@demo.example"), text)
    assert r.status_code == 422 and (code == "NO" or r.json()["code"] == code), r.text
    assert service["calls"] == []


def test_only_doctors_and_hospital_admins(client, service):
    good = "tbp_lv_A,age_approx,sex\n1,2,male\n"
    assert send(client, staff_login(client, "admin@demo.example"), good).status_code == 200
    for token in (staff_login(client, "tech@demo.example"), patient_login(client)):
        assert send(client, token, good).status_code == 403 and client.get(f"{API}/tbp/info", headers=auth(token)).status_code == 403


def test_no_score_without_the_model_or_with_a_bad_answer(client, service):
    doctor, good = staff_login(client, "doctor@demo.example"), "tbp_lv_A,age_approx,sex\n1,2,male\n"
    service["answer"] = httpx.Response(500, text="boom")
    assert send(client, doctor, good).json()["code"] == "MODEL_UNAVAILABLE"
    service["answer"] = httpx.Response(200, json=dict(model_name="m", model_version="v1", cutoff=0.1, lesions=[]))  # one row sent, none back
    assert send(client, doctor, good).json()["code"] == "MODEL_UNAVAILABLE"
    service["info"] = dict(INFO, installed=False, columns=[], cutoff=None)
    r = send(client, doctor, good)
    assert r.status_code == 503 and r.json()["code"] == "MODEL_NOT_INSTALLED"
