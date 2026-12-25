"""Treatment response on CT (objective O5). Staff only, and apart from the skin photo analysis: other data, no model."""
from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.deps import require_roles
from app.models import User
from app.schemas.ct_response import CtResult
from app.services import ct_response

router = APIRouter(prefix="/ct-response", tags=["treatment response on ct"])


@router.post("", response_model=CtResult)
async def assess(request: Request, response: Response, files: list[UploadFile] = File(...), actor: User = Depends(require_roles("hospital_admin", "doctor")),
                 db: AsyncSession = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    return await ct_response.assess(db, files, actor, request)
