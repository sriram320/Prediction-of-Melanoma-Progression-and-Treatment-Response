"""The quick check of one photo: only four answers, "cannot tell" whenever in doubt, and nothing kept."""
import hashlib
import inspect
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import quickcheck as q
from app.main import app

MODELS = Path(__file__).resolve().parents[1] / "models"
FOLDER, V2 = MODELS / q.NAME / q.VERSION, MODELS / "melanotrack-longitudinal" / "v2"
needs_model = pytest.mark.skipif(not ((FOLDER / q.FILE).exists() and (V2 / "classifier.onnx").exists()), reason="quick check model not installed")
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "OTHER"]
ALL = dict(phone=True, other=True, dermoscopy=True)
# embedding = (needs a doctor, benign, other, not skin): each number drives one output
TOY = dict(phone=dict(mean=[0] * 4, scale=[1] * 4, coef=np.eye(3, 4).tolist(), intercept=[0] * 3), not_skin=dict(mean=[0] * 4, scale=[1] * 4, coef=[[0, 0, 0, 1]], intercept=[-5]),
           cutoffs=dict(doctor=0.5, other=0.8, not_skin=0.5, dermoscopy=0.3))


def ask(emb, logits=None, kind=q.PHONE, shown=ALL, rejected=False, warning=False):
    return q.decide(TOY, shown, kind, np.array(emb, float), np.zeros(9) if logits is None else np.array(logits, float), CLASSES, 1.0, rejected, warning)[0]


def test_phone_answers():
    assert ask([5, 0, 0, 0]) == q.SEE
    assert ask([0, 0, 5, 0]) == q.OTHER
    assert ask([0, 5, 0, 0]) == q.CANNOT          # "benign" is never an answer
    assert ask([0, 0, 1, 0]) == q.CANNOT          # not sure enough
    assert ask([5, 0, 0, 9]) == q.NOT_SKIN
    assert ask([0, 0, 5, 0], warning=True) == q.CANNOT  # a poor photo never gets "another skin problem"
    assert ask([5, 0, 0, 0], warning=True) == q.SEE     # but a warning still counts


def test_dermoscopy_answers():
    for k in (0, 2, 7):  # melanoma, BCC, SCC
        assert ask([0] * 4, np.eye(9)[k] * 5, q.DERMOSCOPY) == q.SEE
    assert ask([0] * 4, np.eye(9)[1] * 5, q.DERMOSCOPY) == q.CANNOT
    assert ask([0] * 4, np.eye(9)[0] * 5, q.DERMOSCOPY, rejected=True) == q.CANNOT
    assert ask([0, 0, 5, 0], np.eye(9)[1] * 5, q.DERMOSCOPY) == q.CANNOT  # "another skin problem" is for phone photos only


def test_switched_off_answers_become_cannot_tell():
    off = dict(phone=False, other=False, dermoscopy=False)
    assert ask([5, 0, 0, 0], shown=off) == q.CANNOT
    assert ask([0, 0, 5, 0], shown=dict(off, phone=True)) == q.CANNOT
    assert ask([0] * 4, np.eye(9)[0] * 5, q.DERMOSCOPY, shown=off) == q.CANNOT
    assert ask([0, 0, 0, 9], shown=off) == q.NOT_SKIN


def test_a_broken_number_is_cannot_tell():
    assert ask([np.nan, 0, 0, 0]) == q.CANNOT
    assert ask([0] * 4, [np.inf] * 9, q.DERMOSCOPY) == q.CANNOT


def test_the_photo_is_never_written_or_logged():
    from app import main

    code = inspect.getsource(q) + inspect.getsource(main.quick_check)
    for word in ("tempfile", ".write", "imwrite", ".save(", "log.", "print(", "form("):
        assert word not in code, word


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODELS_ROOT", str(MODELS))
    q.get_model.cache_clear()
    yield TestClient(app)
    q.get_model.cache_clear()


def png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_missing_model_is_reported(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS_ROOT", str(tmp_path))
    assert client.get("/quick/info").json()["installed"] is False
    assert client.post("/quick/check?kind=phone", content=png(np.zeros((300, 300, 3)))).status_code == 503


@needs_model
def test_installed_model_is_the_frozen_one():
    frozen = json.loads((MODELS.parents[1] / "training" / "quickcheck" / "frozen.json").read_text(encoding="utf-8"))
    assert q.SHA256 == frozen["model_sha256"] == hashlib.sha256((FOLDER / q.FILE).read_bytes()).hexdigest()


@needs_model
def test_what_is_shown_follows_the_test():
    r = json.loads((MODELS.parents[1] / "results" / "quickcheck_2026-12-25" / "results.json").read_text(encoding="utf-8"))
    assert q.SHOWN == r["shown"]
    assert q.SHOWN["phone"] == (r["phone_ddi"]["All"]["malignant_vs_benign"]["ci"][0] > 0.70)
    assert q.SHOWN["dermoscopy"] == (r["dermoscopy_milk10k_test"]["cancer_vs_benign"]["ci"][0] > 0.70)


@needs_model
def test_pictures_that_are_not_skin(client):
    """Drawn here, so nothing is downloaded: a page of text lines, a chessboard, a colour chart."""
    page = np.full((900, 700, 3), 255)
    page[60:860:28, 60:640] = 20
    page[64:860:28, 60:640:9] = 20
    board = np.kron(np.indices((8, 8)).sum(0) % 2, np.ones((80, 80)))[..., None] * [255, 255, 255]
    chart = np.zeros((600, 600, 3))
    for i, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]):
        chart[:, i * 100:(i + 1) * 100] = c
    got = {n: client.post("/quick/check?kind=phone", content=png(a)).json()["answer"] for n, a in (("page", page), ("board", board), ("chart", chart))}
    assert q.SEE not in got.values() and q.OTHER not in got.values(), got


@needs_model
def test_bad_requests(client):
    assert client.post("/quick/check?kind=phone", content=b"not a picture").status_code == 422
    assert client.post("/quick/check?kind=xray", content=png(np.zeros((300, 300, 3)))).status_code == 422
    assert client.post("/quick/check?kind=phone", content=png(np.full((20, 20, 3), 120))).json()["reason"] == "too_small"
