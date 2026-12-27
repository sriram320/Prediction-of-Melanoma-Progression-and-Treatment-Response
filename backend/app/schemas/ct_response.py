"""Treatment response on CT: change measured from tumour outlines. Never stored, not linked to a patient record."""
from typing import Literal

from pydantic import BaseModel


class CtLesion(BaseModel):
    lesion: int
    site: str
    state: Literal["still_there", "merged", "gone", "new"]
    assessable: bool  # False: its place was not scanned at the other visit, so it is in neither total
    before_mm3: float
    after_mm3: float
    merged_into: int | None


class CtResult(BaseModel):
    patient: str
    label: Literal["shrinking", "stable", "growing"] | None
    ratio: float | None
    before_mm3: float
    after_mm3: float
    images_before: int
    images_after: int
    still_there: int
    merged: int
    gone: int
    new: int
    not_assessable: int
    lesions: list[CtLesion]
