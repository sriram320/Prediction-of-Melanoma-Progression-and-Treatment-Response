"""SCIN overlap check (training/datasets/PROTOCOL.md): file hashes against the v3 serial images, MILK10k and PAD-UFES-20.

SCIN has no ISIC identifiers, so only exact file-content matches (MD5 of the bytes) can be found.
A zero count does not rule out a re-encoded copy of the same photograph. Writes the SCIN overlap into results.json.
"""
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "training" / "data" / "datasets"
OUT = REPO / "results" / "datasets_2026-12-24" / "results.json"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    scin = [p for p in (DATA / "scin" / "images").rglob("*") if p.is_file()]
    with ThreadPoolExecutor(8) as pool:
        scin_md5 = dict(zip([p.name for p in scin], pool.map(md5, scin)))
    serial = set(pd.read_csv(DATA / "serial_md5.csv").md5)
    milk = set()
    with zipfile.ZipFile(DATA / "milk10k" / "MILK10k_Training_Input.zip") as z:
        for n in z.namelist():
            if n.lower().endswith((".jpg", ".jpeg", ".png")):
                milk.add(hashlib.md5(z.read(n)).hexdigest())
    pad = {p.name: md5(p) for p in (DATA / "pad_ufes_20").glob("*.jpg")}
    s = set(scin_md5.values())
    res = dict(images_hashed=len(scin_md5), distinct_md5=len(s),
               matches_v3_serial_images=len(s & serial), matches_MILK10k=len(s & milk),
               matches_PAD_UFES_20=len(s & set(pad.values())),
               note="Exact byte matches only. SCIN has no ISIC IDs; a re-encoded copy of a photo would not be found.")
    r = json.loads(OUT.read_text(encoding="utf-8"))
    r["SCIN"]["overlap_check"] = res
    OUT.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
