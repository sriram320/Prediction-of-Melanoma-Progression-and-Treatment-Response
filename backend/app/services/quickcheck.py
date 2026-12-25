"""Quick check of one photo. The photo is the raw request body and is held in memory only: a form upload would be spooled to a temporary
file. Nothing is stored except an audit row that a check was made, without the photo, the answer or a patient."""
import httpx
from fastapi import Request
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.errors import AppError
from app.models import User
from app.schemas.quickcheck import QuickInfo, QuickResult
from app.services import imaging, ml_client
from app.services.audit import write_audit

MAX_BYTES, TIMEOUT_S = 25_000_000, 60


async def _call(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        async with httpx.AsyncClient(base_url=settings.ml_service_url, transport=ml_client.transport, timeout=TIMEOUT_S) as client:
            return await client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise AppError(503, "MODEL_UNAVAILABLE", "The model service cannot be reached. The photo was not checked.") from exc


async def info() -> QuickInfo:
    r = await _call("GET", "/quick/info")
    try:
        if r.status_code != 200:
            raise ValueError
        return QuickInfo.model_validate_json(r.content)
    except (ValueError, ValidationError) as exc:
        raise AppError(503, "MODEL_UNAVAILABLE", "The quick check model did not answer.") from exc


async def _body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise AppError(413, "FILE_TOO_LARGE", "The photo is larger than 25 MB")
    return bytes(data)


async def check(db: AsyncSession, request: Request, kind: str, actor: User) -> QuickResult:
    data = await _body(request)
    mime = imaging.sniff_mime(data)
    if mime not in (imaging.JPEG, imaging.PNG):
        raise AppError(422, "NOT_A_PHOTO", "Please use a JPEG or PNG photo")
    try:
        photo = await run_in_threadpool(imaging.prepare_scan, data, mime)
    except imaging.UploadRejected as exc:
        raise AppError(422, "NOT_A_PHOTO", str(exc)) from exc
    r = await _call("POST", "/quick/check", params={"kind": kind, "quality_warning": bool(photo.quality_flags)}, content=photo.data)
    try:
        if r.status_code != 200:
            raise ValueError
        result = QuickResult.model_validate_json(r.content)
    except (ValueError, ValidationError) as exc:
        raise AppError(503, "MODEL_UNAVAILABLE", "The quick check did not give a valid answer. The photo was not checked.") from exc
    result.quality_flags = photo.quality_flags
    await write_audit(db, "quick.check", user=actor, request=request, details={"model": f"{result.model_name} {result.model_version}", "kind": kind})
    await db.commit()
    return result
