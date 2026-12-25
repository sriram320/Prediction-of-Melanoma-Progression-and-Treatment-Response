"""Quick check of one photo: one careful answer, never a score, never stored."""
from typing import Literal

from pydantic import BaseModel


class QuickInfo(BaseModel):
    installed: bool
    model_name: str
    model_version: str
    shown: dict[str, bool]


class QuickResult(BaseModel):
    model_name: str
    model_version: str
    answer: Literal["see_dermatologist", "other_skin_problem", "cannot_tell", "not_skin"]
    reason: str
    quality_flags: list[str] = []
