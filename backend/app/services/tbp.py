"""3D body scan lesions (objective O2): reads the uploaded CSV, asks the ml-service, returns the answer. Nothing is stored except an
audit row with counts: no measurement, no score, no link to a patient, a lesion or a photo result."""
import csv
import io

import httpx
from fastapi import Request, UploadFile
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import AppError
from app.models import User
from app.schemas.tbp import TbpInfo, TbpLesion, TbpResult
from app.services import ml_client
from app.services.audit import write_audit

MAX_BYTES, LABEL_COLUMNS, LABEL_LENGTH = 1_000_000, ("lesion", "isic_id"), 60


async def _call(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        async with httpx.AsyncClient(base_url=settings.ml_service_url, transport=ml_client.transport, timeout=30) as client:
            return await client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise AppError(503, "MODEL_UNAVAILABLE", "The model service cannot be reached. No score was made.") from exc


async def info() -> TbpInfo:
    r = await _call("GET", "/tbp/info")
    if r.status_code != 200:
        raise AppError(503, "MODEL_UNAVAILABLE", "The 3D body scan model did not answer. No score was made.")
    return TbpInfo.model_validate_json(r.content)


def read_csv(data: bytes, required: list[str], max_lesions: int) -> tuple[list[str], list[dict]]:
    """(labels, rows with only the columns the model needs). Every other column is dropped here and goes nowhere."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AppError(422, "NOT_A_CSV", "This is not a CSV text file (UTF-8)") from exc
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        header = [h.strip() for h in reader.fieldnames or []]
        if missing := [c for c in required if c not in header]:
            shown = ", ".join(missing[:6]) + (f" and {len(missing) - 6} more" if len(missing) > 6 else "")
            raise AppError(422, "COLUMNS_MISSING", f"The file has no column {shown}")
        if len(set(header)) != len(header):
            raise AppError(422, "COLUMNS_REPEATED", "A column name appears twice in the file")
        reader.fieldnames = header
        rows = []
        for r in reader:
            if any((v or "").strip() for k, v in r.items() if k is not None):
                rows.append(r)
            if len(rows) > max_lesions:
                raise AppError(422, "TOO_MANY_ROWS", f"At most {max_lesions} lesions per file")
    except csv.Error as exc:
        raise AppError(422, "NOT_A_CSV", "The file cannot be read as CSV") from exc
    if not rows:
        raise AppError(422, "NO_ROWS", "The file has no lesions")
    column = next((c for c in LABEL_COLUMNS if c in header), None)
    labels = [((r.get(column) or "").strip() if column else "")[:LABEL_LENGTH] or f"Row {k}" for k, r in enumerate(rows, 1)]
    return labels, [{c: (r.get(c) or "").strip() for c in required} for r in rows]


async def score(db: AsyncSession, upload: UploadFile, actor: User, request: Request) -> TbpResult:
    data = await upload.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise AppError(422, "FILE_TOO_LARGE", "The file is larger than 1 MB")
    model = await info()
    if not model.installed:
        raise AppError(503, "MODEL_NOT_INSTALLED", "The 3D body scan model is not installed. No score was made.")
    labels, rows = read_csv(data, model.columns, model.max_lesions)
    r = await _call("POST", "/tbp/score", json={"rows": rows})
    try:
        if r.status_code != 200:
            raise ValueError
        body = r.json()
        if len(body["lesions"]) != len(rows):
            raise ValueError
        result = TbpResult(**{k: body[k] for k in ("model_name", "model_version", "cutoff")},
                           lesions=[TbpLesion(label=label, **x) for label, x in zip(labels, body["lesions"])])
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        raise AppError(503, "MODEL_UNAVAILABLE", "The 3D body scan model did not give a valid answer. No score was made.") from exc
    await write_audit(db, "tbp.score", user=actor, request=request, details={
        "model": f"{result.model_name} {result.model_version}", "lesions": len(rows), "scored": sum(x.score is not None for x in result.lesions)})
    await db.commit()
    return result
