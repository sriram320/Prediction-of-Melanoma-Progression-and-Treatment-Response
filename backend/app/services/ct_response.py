"""Treatment response on CT (objective O5): compares radiologists' tumour outlines at baseline and follow-up. A calculation, not a
model; rules and limits: docs/CT_RESPONSE_RULES.md. Nothing is stored except an audit row with the number of images."""
import csv
import io
import math
import re
import struct
import zlib

import numpy as np
from fastapi import Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.errors import AppError
from app.models import User
from app.schemas.ct_response import CtLesion, CtResult
from app.services.audit import write_audit

SHRINKING, GROWING = 0.70, 1.30  # total at follow-up / total at baseline
MAX_IMAGES, MAX_MASK_BYTES, MAX_TABLE_BYTES = 12, 10_000_000, 1_000_000
MAX_UNPACKED, CHUNK, MAX_LESION_ID = 2_000_000_000, 4_000_000, 10_000
MASK_NAME = re.compile(r"([A-Za-z0-9-]{1,40})_(BL|FU)_mask_(\d{1,3})\.nii\.gz")
TABLE_NAME = re.compile(r"([A-Za-z0-9-]{1,40})\.csv")
WHOLE_NUMBERS = {2: "u1", 4: "<i2", 8: "<i4", 512: "<u2"}
COLUMNS = ("lesion_id", "lesion_type", "topology_class", "merged_into", "img_id_bl", "img_id_fu", "cog_propagated", "cog_backpropagated")
VISIT = {"BL": "baseline", "FU": "follow-up"}


def refuse(code: str, detail: str) -> AppError:
    return AppError(422, code, detail)


def read_mask(data: bytes) -> tuple[dict[int, float], tuple[int, int, int]]:
    """({lesion number: volume in mm3}, image size). Unpacked piece by piece: a whole-body outline can be more than 1 GB."""
    gz = zlib.decompressobj(31)
    start = gz.decompress(data, 352)
    if len(start) < 352 or start[:4] != b"\x5c\x01\x00\x00" or start[344:347] != b"n+1":
        raise ValueError("not a NIfTI file")
    dim, spacing = struct.unpack("<8h", start[40:56]), np.array(struct.unpack("<8f", start[76:108])[1:4], float)
    kind, offset = struct.unpack("<h", start[70:72])[0], int(struct.unpack("<f", start[108:112])[0])
    size = dim[1:4]
    if dim[0] < 3 or min(size) < 1 or any(d > 1 for d in dim[4:dim[0] + 1]) or kind not in WHOLE_NUMBERS or not 352 <= offset <= 100_000:
        raise ValueError("not a 3D outline")
    if not (np.isfinite(spacing).all() and (spacing > 0).all()):
        raise ValueError("no voxel size")
    kind = np.dtype(WHOLE_NUMBERS[kind])
    skip, left = offset - 352, math.prod(size) * kind.itemsize
    if left > MAX_UNPACKED:
        raise ValueError("too large")
    counts, rest = np.zeros(MAX_LESION_ID + 1, np.int64), b""
    while left:
        piece = gz.decompress(gz.unconsumed_tail, CHUNK)
        if not piece:
            raise ValueError("the file ends too early")
        if skip:
            piece, skip = piece[skip:], max(0, skip - len(piece))
        piece = piece[:left]
        left -= len(piece)
        piece = rest + piece
        whole = len(piece) - len(piece) % kind.itemsize
        voxels, rest = np.frombuffer(piece[:whole], kind), piece[whole:]
        voxels = voxels[voxels != 0]
        if len(voxels):
            if voxels.min() < 0 or voxels.max() > MAX_LESION_ID:
                raise ValueError("not a lesion number")
            counts += np.bincount(voxels, minlength=len(counts))
    return {int(k): float(counts[k] * spacing.prod()) for k in np.flatnonzero(counts)}, size


def read_table(data: bytes) -> dict[int, dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if missing := [c for c in COLUMNS if c not in (reader.fieldnames or [])]:
        raise refuse("COLUMNS_MISSING", f"The lesion table has no column {', '.join(missing)}")
    rows = {}
    for r in reader:
        k = int(r["lesion_id"])
        if k in rows:
            raise refuse("TABLE_MISMATCH", f"Lesion {k} is in the lesion table twice")
        rows[k] = dict(site=(r["lesion_type"] or "").strip()[:60] or "unclear", change=r["topology_class"], into=int(float(r["merged_into"])) if r["merged_into"] else None,
                       BL=int(float(r["img_id_bl"])), FU=int(float(r["img_id_fu"])), place_fu=r["cog_propagated"], place_bl=r["cog_backpropagated"])
    return rows


def outside(place: str | None, size: tuple[int, int, int]) -> bool:
    """True if the place where the lesion should be is known and lies outside the scan."""
    if not (place or "").strip():
        return False
    x, y, z = map(float, place.split())
    return not (0 <= x < size[0] and 0 <= y < size[1] and 0 <= z <= size[2] - 1)


def label_of(ratio: float | None) -> str | None:
    if ratio is None:
        return None
    return "shrinking" if ratio <= SHRINKING else "growing" if ratio >= GROWING else "stable"


def compare(masks: dict[tuple[str, int], bytes], table: bytes, patient: str) -> CtResult:
    volumes, sizes = {"BL": {}, "FU": {}}, {}
    for (when, image), data in sorted(masks.items()):
        try:
            found, sizes[when, image] = read_mask(data)
        except (ValueError, struct.error, zlib.error) as exc:
            raise refuse("NOT_AN_OUTLINE", f"The {VISIT[when]} outline {image:02d} cannot be read as a tumour outline") from exc
        if twice := volumes[when].keys() & found.keys():
            raise refuse("LESION_TWICE", f"Lesion {min(twice)} is outlined in two {VISIT[when]} images, so it would count twice")
        volumes[when].update(found)
    before, after = volumes["BL"], volumes["FU"]
    try:
        rows = read_table(table)
    except (ValueError, TypeError, csv.Error) as exc:
        raise refuse("NOT_A_TABLE", "The lesion table cannot be read") from exc
    for when in VISIT:
        if lost := {r[when] for r in rows.values()} - {i for w, i in masks if w == when}:
            raise refuse("IMAGE_MISSING", f"The lesion table names {VISIT[when]} image {min(lost):02d}, but its outline was not uploaded")
    if rows.keys() != before.keys() | after.keys():
        raise refuse("TABLE_MISMATCH", "The lesions in the table are not the lesions in the outlines")

    lesions = []
    for k, r in sorted(rows.items()):
        if k in before and k in after:
            state, fits = "still_there", r["change"] in ("UNCHANGED", "MERGING")
        elif k in before:
            merged = r["change"] == "MERGING"
            state, fits = "merged" if merged else "gone", r["into"] in after if merged else r["change"] == "DISAPPEARING"
        else:
            state, fits = "new", r["change"] == "NEWLYAPPEARING"
        if not fits:
            raise refuse("TABLE_MISMATCH", f"The table and the outlines do not agree about lesion {k}")
        try:
            unseen = (state == "gone" and outside(r["place_fu"], sizes["FU", r["FU"]])) or (state == "new" and outside(r["place_bl"], sizes["BL", r["BL"]]))
        except ValueError as exc:
            raise refuse("NOT_A_TABLE", "The lesion table cannot be read") from exc
        lesions.append(CtLesion(lesion=k, site=r["site"], state=state, assessable=not unseen, before_mm3=before.get(k, 0.0), after_mm3=after.get(k, 0.0),
                                merged_into=r["into"] if state == "merged" else None))
    counted = [x for x in lesions if x.assessable]
    total_before, total_after = (sum(getattr(x, f) for x in counted) for f in ("before_mm3", "after_mm3"))
    ratio = total_after / total_before if total_before else None
    return CtResult(patient=patient, label=label_of(ratio), ratio=ratio, before_mm3=total_before, after_mm3=total_after,
                    images_before=sum(w == "BL" for w, _ in masks), images_after=sum(w == "FU" for w, _ in masks), lesions=lesions,
                    **{s: sum(x.state == s for x in counted) for s in ("still_there", "merged", "gone", "new")},
                    not_assessable=len(lesions) - len(counted))


async def assess(db: AsyncSession, uploads: list[UploadFile], actor: User, request: Request) -> CtResult:
    masks, tables, patients = {}, [], set()
    for u in uploads:
        name = (u.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        mask, table = MASK_NAME.fullmatch(name), TABLE_NAME.fullmatch(name)
        if not (mask or table):
            raise refuse("WRONG_FILE_NAME", "Use the file names of the dataset: ID_BL_mask_00.nii.gz, ID_FU_mask_00.nii.gz and ID.csv")
        patients.add((mask or table)[1])
        limit = MAX_MASK_BYTES if mask else MAX_TABLE_BYTES
        data = await u.read(limit + 1)
        if len(data) > limit:
            raise refuse("FILE_TOO_LARGE", f"An outline may be at most {MAX_MASK_BYTES // 1_000_000} MB and the table {MAX_TABLE_BYTES // 1_000_000} MB")
        if table:
            tables.append(data)
        elif (key := (mask[2], int(mask[3]))) in masks:
            raise refuse("FILE_TWICE", f"The {VISIT[key[0]]} outline {key[1]:02d} was uploaded twice")
        else:
            masks[key] = data
        if len(masks) > MAX_IMAGES:
            raise refuse("TOO_MANY_FILES", f"At most {MAX_IMAGES} outlines")
    if len(patients) > 1:
        raise refuse("MIXED_PATIENTS", "The files belong to more than one patient")
    if len(tables) != 1:
        raise refuse("TABLE_MISSING", "Add the lesion table (ID.csv) once")
    for when, text in VISIT.items():
        if not any(w == when for w, _ in masks):
            raise refuse("VISIT_MISSING", f"There is no {text} outline")
    result = await run_in_threadpool(compare, masks, tables[0], patients.pop())
    await write_audit(db, "ct.response", user=actor, request=request, details={"images": len(masks)})
    await db.commit()
    return result
