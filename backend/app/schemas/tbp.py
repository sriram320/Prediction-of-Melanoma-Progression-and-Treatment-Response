"""3D body scan lesions: scores of a model of its own, never stored with or compared to the photo results."""
from pydantic import BaseModel


class TbpInfo(BaseModel):
    installed: bool
    model_name: str
    model_version: str
    cutoff: float | None = None
    columns: list[str] = []
    max_lesions: int


class TbpEffect(BaseModel):
    key: str
    score_without: float


class TbpLesion(BaseModel):
    label: str
    score: float | None
    flagged: bool | None
    effects: list[TbpEffect]
    outside_training: list[str]
    head_neck: bool
    errors: list[str]


class TbpResult(BaseModel):
    model_name: str
    model_version: str
    cutoff: float
    lesions: list[TbpLesion]
