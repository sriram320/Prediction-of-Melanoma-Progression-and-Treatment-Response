"""MelanoTrack ml-service. Internal only (no published port); called by the backend inference worker.

POST /infer (multipart): a `payload` field with LesionSequenceInput JSON, plus one file per image named by its
image_id. Responds with PredictionOutput. Any failure is a non-200 response; the backend then stores a referral
with reason `model_error` (NFR-03), so this service never needs to guess a safe default.
"""
import io
import logging
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import tbp
from .adapters import get_adapter
from .contract import LesionSequenceInput, PredictionOutput

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ml-service")
MAX_IMAGES = 64
Image.MAX_IMAGE_PIXELS = 64_000_000


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Loads the model at start, so a missing model shows in the log at once and not at the first analysis."""
    health = (await run_in_threadpool(get_adapter)).health()
    log.info("Model: %s %s", health["model_name"], health["model_version"])
    yield


app = FastAPI(title="MelanoTrack ml-service", version="0.1.0", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    adapter = get_adapter()
    return {"status": "ok", "adapter": adapter.name, **adapter.health()}


def _decode(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


@app.post("/infer", response_model=PredictionOutput)
async def infer(request: Request) -> PredictionOutput:
    form = await request.form(max_files=MAX_IMAGES, max_fields=8)
    try:
        seq = LesionSequenceInput.model_validate_json(form.get("payload") or "")
    except ValidationError as exc:
        raise HTTPException(422, f"Invalid payload: {exc.errors()[0]['msg']}") from exc
    wanted = [img.image_id for visit in seq.visits for img in visit.images]
    if not wanted:
        raise HTTPException(422, "The sequence contains no images")
    adapter = get_adapter()
    decode = getattr(adapter, "decode", _decode)  # v3 decodes large JPEGs as in its training
    images = {}
    for image_id in wanted:
        part = form.get(image_id)
        if part is None or isinstance(part, str):
            raise HTTPException(422, f"Image part '{image_id}' is missing")
        try:
            images[image_id] = await run_in_threadpool(decode, await part.read())
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(422, f"Image '{image_id}' cannot be decoded") from exc

    started = time.perf_counter()
    try:
        result = await run_in_threadpool(adapter.predict, seq, images)
    except Exception as exc:  # reported to the backend, which turns it into a referral
        log.exception("Adapter %s failed", adapter.name)
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    log.info("Inferred %d visits / %d images in %.0f ms", len(seq.visits), len(images),
             (time.perf_counter() - started) * 1000)
    return result


@app.get("/tbp/info")
def tbp_info() -> dict:
    """The 3D body scan model (app/tbp.py): a model of its own, apart from /infer. A missing file is reported, not an error."""
    out = dict(model_name=tbp.NAME, model_version=tbp.VERSION, max_lesions=tbp.MAX_LESIONS)
    try:
        m = tbp.get_model()
    except FileNotFoundError:
        return dict(out, installed=False)
    return dict(out, installed=True, cutoff=m.cutoff, columns=m.required)


class TbpRows(BaseModel):
    rows: list[dict[str, str]] = Field(min_length=1, max_length=tbp.MAX_LESIONS)


@app.post("/tbp/score")
def tbp_score(body: TbpRows) -> dict:
    try:
        m = tbp.get_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, "The 3D body scan model is not installed") from exc
    return dict(model_name=tbp.NAME, model_version=tbp.VERSION, cutoff=m.cutoff, lesions=m.score_rows(body.rows))
