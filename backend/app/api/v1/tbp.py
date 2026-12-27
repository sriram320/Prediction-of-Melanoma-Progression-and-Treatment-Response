"""3D body scan lesions (objective O2). Apart from the photo analysis on purpose: other data, another model, another score."""
from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.deps import require_roles
from app.models import User
from app.schemas.tbp import TbpInfo, TbpResult
from app.services import tbp

router = APIRouter(prefix="/tbp", tags=["3d body scan"])
AIResults = Depends(require_roles("hospital_admin", "doctor"))


@router.get("/info", response_model=TbpInfo)
async def info(_: User = AIResults):
    return await tbp.info()


@router.post("/score", response_model=TbpResult)
async def score(request: Request, file: UploadFile = File(...), actor: User = AIResults, db: AsyncSession = Depends(get_db)):
    return await tbp.score(db, file, actor, request)
