"""Quick check of one photo. Staff only: patients see released reports, never an unreviewed answer."""
from typing import Literal

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.deps import require_roles
from app.models import User
from app.schemas.quickcheck import QuickInfo, QuickResult
from app.services import quickcheck

router = APIRouter(prefix="/quick", tags=["quick check"])
AIResults = Depends(require_roles("hospital_admin", "doctor"))


@router.get("/info", response_model=QuickInfo)
async def info(_: User = AIResults):
    return await quickcheck.info()


@router.post("/check", response_model=QuickResult)
async def check(request: Request, response: Response, kind: Literal["phone", "dermoscopy"], actor: User = AIResults,
                db: AsyncSession = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    return await quickcheck.check(db, request, kind, actor)
