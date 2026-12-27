"""Treatment response on CT: volumes from the outlines, the written limits, no result from incomplete files, and nothing stored."""
import gzip
import os
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from app.services import ct_response as ct
from tests.conftest import API, STORAGE_DIR, auth, patient_login, staff_login
from tests.helpers import db_conn

HEAD = "lesion_id,lesion_type,topology_class,merged_into,img_id_bl,img_id_fu,cog_propagated,cog_backpropagated\n"


def outline(blocks, shape=(20, 20, 30), spacing=(1.0, 1.0, 2.0), kind=("<i2", 4), offset=352):
    """A gzipped NIfTI file. blocks = {lesion number: number of voxels}, one after the other."""
    v, at = np.zeros(int(np.prod(shape)), kind[0]), 5
    for k, n in blocks.items():
        v[at:at + n], at = k, at + n + 3
    h = bytearray(offset)
    h[0:4], h[344:348] = struct.pack("<i", 348), b"n+1\0"
    h[40:56], h[70:72], h[76:108], h[108:112] = struct.pack("<8h", 3, *shape, 1, 1, 1, 1), struct.pack("<h", kind[1]), struct.pack("<8f", 1, *spacing, 0, 0, 0, 0), struct.pack("<f", offset)
    return gzip.compress(bytes(h) + v.tobytes())


def row(k, change, into="", fu="1 1 1", bl="1 1 1", site="Liver", images=(0, 0)):
    return f"{k},{site},{change},{into},{images[0]},{images[1]},{fu},{bl}\n"


# 1 stays, 2 merges into 1, 3 is gone, 4 is gone but was outside the follow-up scan, 5 is new
TABLE = HEAD + row(1, "UNCHANGED") + row(2, "MERGING", 1) + row(3, "DISAPPEARING") + row(4, "DISAPPEARING", fu="1 1 -4") + row(5, "NEWLYAPPEARING")
BEFORE, AFTER = {1: 100, 2: 50, 3: 50, 4: 500}, {1: 120, 5: 10}


def files(before=BEFORE, after=AFTER, table=TABLE, pid="abc"):
    return [(f"{pid}_BL_mask_00.nii.gz", outline(before)), (f"{pid}_FU_mask_00.nii.gz", outline(after)), (f"{pid}.csv", table.encode())]


def send(client, token, parts):
    return client.post(f"{API}/ct-response", headers=auth(token), files=[("files", (n, d, "application/octet-stream")) for n, d in parts])


def state():
    stored = sorted(os.path.join(d, f) for d, _, fs in os.walk(STORAGE_DIR) for f in fs)
    with db_conn() as conn:
        return stored, {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("predictions", "explanations", "inference_jobs", "stored_files", "documents", "treatment_events")}


def test_totals_lesions_and_nothing_stored(client):
    doctor, before = staff_login(client, "doctor@demo.example"), state()
    r = send(client, doctor, files())
    assert r.status_code == 200, r.text
    b = r.json()
    assert (b["before_mm3"], b["after_mm3"], b["ratio"], b["label"]) == (400, 260, 0.65, "shrinking")  # 200 and 130 voxels of 2 mm3
    assert [b[k] for k in ("still_there", "merged", "gone", "new", "not_assessable")] == [1, 1, 1, 1, 1]
    assert [(x["lesion"], x["state"], x["assessable"], x["merged_into"]) for x in b["lesions"]] == [
        (1, "still_there", True, None), (2, "merged", True, 1), (3, "gone", True, None), (4, "gone", False, None), (5, "new", True, None)]
    assert r.headers["cache-control"] == "no-store" and state() == before
    with db_conn() as conn:
        assert conn.execute("SELECT details FROM audit_log WHERE action = 'ct.response' ORDER BY id DESC LIMIT 1").fetchone()[0] == {"images": 2}


@pytest.mark.parametrize("ratio,label", [(0, "shrinking"), (0.7, "shrinking"), (0.7001, "stable"), (1, "stable"), (1.2999, "stable"), (1.3, "growing"), (50, "growing"), (None, None)])
def test_labels_at_the_limits(ratio, label):
    assert ct.label_of(ratio) == label


def test_limits_are_the_written_ones():
    rules = (Path(__file__).resolve().parents[2] / "docs" / "CT_RESPONSE_RULES.md").read_text(encoding="utf-8")
    assert re.search(r"Shrinking \| ratio ([\d.]+) or less", rules)[1] == f"{ct.SHRINKING:.2f}"
    assert re.search(r"Growing \| ratio ([\d.]+) or more", rules)[1] == f"{ct.GROWING:.2f}"


def test_exactly_30_percent_and_no_baseline(client):
    doctor, one = staff_login(client, "doctor@demo.example"), HEAD + row(1, "UNCHANGED")
    for n, label in ((70, "shrinking"), (71, "stable"), (129, "stable"), (130, "growing")):
        assert send(client, doctor, files({1: 100}, {1: n}, one)).json()["label"] == label, n
    b = send(client, doctor, files({}, {1: 9}, HEAD + row(1, "NEWLYAPPEARING"))).json()
    assert (b["label"], b["ratio"], b["new"]) == (None, None, 1)
    b = send(client, doctor, files({1: 9}, {}, HEAD + row(1, "DISAPPEARING"))).json()
    assert (b["label"], b["ratio"], b["gone"]) == ("shrinking", 0, 1)


def test_reads_other_number_types_offsets_and_pieces(monkeypatch):
    for kind in (("u1", 2), ("<i2", 4), ("<i4", 8), ("<u2", 512)):
        for piece in (4_000_000, 7):  # 7 bytes: pieces end inside a voxel
            monkeypatch.setattr(ct, "CHUNK", piece)
            assert ct.read_mask(outline({1: 10, 3: 4}, kind=kind, offset=368)) == ({1: 20.0, 3: 8.0}, (20, 20, 30))


@pytest.mark.parametrize("change,code", [
    (lambda f: f[1:], "VISIT_MISSING"), (lambda f: f[:2], "TABLE_MISSING"), (lambda f: f + f[:1], "FILE_TWICE"),
    (lambda f: f + [("other_FU_mask_01.nii.gz", f[1][1])], "MIXED_PATIENTS"), (lambda f: f + [("photo.jpg", b"x")], "WRONG_FILE_NAME"),
    (lambda f: f + [("abc_BL_mask_01.nii.gz", f[0][1])], "LESION_TWICE"),
    (lambda f: [f[0], (f[1][0], f[1][1][:60]), f[2]], "NOT_AN_OUTLINE"), (lambda f: [(f[0][0], b"not gzip"), *f[1:]], "NOT_AN_OUTLINE"),
    (lambda f: [(f[0][0], outline({1: 5}, spacing=(0, 1, 1))), *f[1:]], "NOT_AN_OUTLINE"), (lambda f: [(f[0][0], outline({-1: 5})), *f[1:]], "NOT_AN_OUTLINE"),
    (lambda f: files(table=TABLE.replace("3,Liver,DISAPPEARING,,0,0", "3,Liver,DISAPPEARING,,0,1")), "IMAGE_MISSING"),
    (lambda f: files(table=TABLE + row(9, "UNCHANGED")), "TABLE_MISMATCH"), (lambda f: files(table=TABLE + row(3, "DISAPPEARING")), "TABLE_MISMATCH"),
    (lambda f: files(table=TABLE.replace("3,Liver,DISAPPEARING", "3,Liver,UNCHANGED")), "TABLE_MISMATCH"),
    (lambda f: files(table=TABLE.replace("MERGING,1", "MERGING,3")), "TABLE_MISMATCH"),
    (lambda f: files(table="a,b\n1,2\n"), "COLUMNS_MISSING"), (lambda f: files(table=HEAD + "x,Liver,UNCHANGED,,0,0,,\n"), "NOT_A_TABLE"),
    (lambda f: [*f[:2], ("abc.csv", b"a" * 1_000_001)], "FILE_TOO_LARGE")],
    ids=lambda v: v if isinstance(v, str) else "")
def test_no_result_from_wrong_or_incomplete_files(client, change, code):
    r = send(client, staff_login(client, "doctor@demo.example"), change(files()))
    assert r.status_code == 422 and r.json()["code"] == code, r.text


def test_an_outline_that_unpacks_too_large_is_refused(monkeypatch):
    monkeypatch.setattr(ct, "MAX_UNPACKED", 1000)
    with pytest.raises(ValueError, match="too large"):
        ct.read_mask(outline({1: 5}))


def test_only_doctors_and_hospital_admins(client):
    assert send(client, staff_login(client, "admin@demo.example"), files()).status_code == 200
    for token in (staff_login(client, "tech@demo.example"), patient_login(client)):
        assert send(client, token, files()).status_code == 403
