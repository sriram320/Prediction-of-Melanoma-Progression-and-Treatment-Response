"""The quick check page's API: staff only, one of four answers, and the photo is never stored. The ml-service answer is stubbed."""
import io
import os
import tempfile

import httpx
import numpy as np
import pytest
from PIL import Image

from tests.conftest import API, STORAGE_DIR, auth, patient_login, staff_login
from tests.helpers import db_conn


@pytest.fixture
def service(monkeypatch):
    from app.services import ml_client

    seen = {"calls": [], "answer": dict(model_name="melanotrack-quickcheck", model_version="v1", answer="cannot_tell", reason="below")}

    def reply(request):
        if request.url.path == "/quick/info":
            return httpx.Response(200, json=dict(installed=True, model_name="melanotrack-quickcheck", model_version="v1", shown=dict(phone=False, other=False, dermoscopy=True)))
        seen["calls"].append((dict(request.url.params), request.content))
        return httpx.Response(seen.get("status", 200), json=seen["answer"])

    monkeypatch.setattr(ml_client, "transport", httpx.MockTransport(reply))
    return seen


def jpeg(size=(1600, 1200), exif=False) -> bytes:
    rng = np.random.default_rng(0)
    img, buf = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), np.uint8)), io.BytesIO()
    e = Image.Exif()
    if exif:
        e[0x010F], e[0x0112] = "SecretPhone", 6
    img.save(buf, "JPEG", quality=95, exif=e)
    return buf.getvalue()


def send(client, token, data, kind="phone"):
    return client.post(f"{API}/quick/check?kind={kind}", headers={**auth(token), "Content-Type": "image/jpeg"}, content=data)


def state():
    with db_conn() as conn:
        rows = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("predictions", "explanations", "inference_jobs", "stored_files", "documents")}
    return rows, sorted(os.path.join(d, f) for d, _, fs in os.walk(STORAGE_DIR) for f in fs)


def test_answer_comes_back_and_the_photo_is_not_stored(client, service, monkeypatch):
    def no_file(*a, **k):
        raise AssertionError("a temporary file was opened")

    doctor, before = staff_login(client, "doctor@demo.example"), state()
    photo = jpeg(exif=True)
    assert len(photo) > 1_100_000  # a form upload of this size would be spooled to disk
    for name in ("TemporaryFile", "NamedTemporaryFile", "SpooledTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, no_file)
    r = send(client, doctor, photo)
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "cannot_tell" and r.headers["cache-control"] == "no-store"
    params, sent = service["calls"][0]
    assert params["kind"] == "phone" and b"SecretPhone" not in sent
    assert Image.open(io.BytesIO(sent)).size == (1200, 1600)  # turned upright as the phone meant it
    assert state() == before


def test_the_audit_row_has_no_answer(client, service):
    send(client, staff_login(client, "doctor@demo.example"), jpeg((700, 700)), "dermoscopy")
    with db_conn() as conn:
        details = conn.execute("SELECT details FROM audit_log WHERE action = 'quick.check' ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert details == {"model": "melanotrack-quickcheck v1", "kind": "dermoscopy"}


def test_patients_and_strangers_cannot_use_it(client, service):
    assert client.post(f"{API}/quick/check?kind=phone", content=jpeg((700, 700))).status_code == 401
    assert client.get(f"{API}/quick/info").status_code == 401
    patient = patient_login(client)
    assert send(client, patient, jpeg((700, 700))).status_code == 403
    assert service["calls"] == []


def test_wrong_files_and_wrong_answers_are_refused(client, service, monkeypatch):
    from app.services import quickcheck

    doctor = staff_login(client, "doctor@demo.example")
    assert send(client, doctor, b"%PDF-1.4 x").status_code == 422
    assert send(client, doctor, b"").status_code == 422
    assert send(client, doctor, jpeg((700, 700)), "xray").status_code == 422
    assert service["calls"] == []
    service["answer"]["answer"] = "benign"  # not one of the four answers
    assert send(client, doctor, jpeg((700, 700))).status_code == 503
    service["status"] = 500
    assert send(client, doctor, jpeg((700, 700))).status_code == 503
    monkeypatch.setattr(quickcheck, "MAX_BYTES", 1000)
    assert send(client, doctor, jpeg((700, 700))).status_code == 413
