"""WP8 step 1: tables and tumour masks of Longitudinal-CT, without the CT scans.

Source: an UNOFFICIAL mirror (huggingface.co/datasets/linghs007/Longitudinal-CT, pinned revision), because the official server
fdat.uni-tuebingen.de did not answer. Licence of the data: CC BY-NC 4.0 (DOI record 10.57754/FDAT.75kj1-64747).
Reads single files out of each patient zip with HTTP range requests; every file is checked against the zip's own CRC-32.
Data goes to D:/datasets/longct_hf (never into git). Safe to repeat.

  python training/wp8/fetch.py
"""
import hashlib
import json
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "42d48bb26822777a87df777a2e5c94077314401d"
BASE = "https://huggingface.co"
FILES = f"{BASE}/datasets/linghs007/Longitudinal-CT/resolve/{REVISION}/"
OUT = Path("D:/datasets/longct_hf")
TABLES = ["lesions_metadata.csv", "patients_labels.csv", "data_split.json", "dataset_stats.json", "metadata_files.zip", "README.md"]
got = 0


def fetch(url, span=None):
    global got
    for k in range(6):
        try:
            headers = {"User-Agent": "python"} | ({"Range": f"bytes={span[0]}-{span[1]}"} if span else {})
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                assert not span or r.status == 206
                data = r.read()
                got += len(data)
                return data
        except Exception as e:  # noqa: BLE001  (network trouble of any kind: try again)
            error = e
            time.sleep(2 * (k + 1))
    raise error


def members(path, size):
    """The zip's file list, read from its end: (name, method, crc, packed size, size, offset)."""
    tail = fetch(FILES + path, (max(0, size - 65536), size - 1))
    i = tail.rfind(b"PK\5\6")
    count, length, start = struct.unpack("<HII", tail[i + 10:i + 20])
    first = size - len(tail)
    listing = tail[start - first:start - first + length] if start >= first else fetch(FILES + path, (start, start + length - 1))
    out, p = [], 0
    while listing[p:p + 4] == b"PK\1\2":
        method, = struct.unpack("<H", listing[p + 10:p + 12])
        crc, packed, full, n, extra, comment = struct.unpack("<IIIHHH", listing[p + 16:p + 34])
        offset, = struct.unpack("<I", listing[p + 42:p + 46])
        out.append((listing[p + 46:p + 46 + n].decode(), method, crc, packed, full, offset))
        p += 46 + n + extra + comment
    assert len(out) == count
    return out


def patient(entry):
    names, sums = [], {}
    for name, method, crc, packed, full, offset in members(entry["path"], entry["size"]):
        names.append((name, crc, full))
        if "_mask_" not in name:
            continue
        target = OUT / "masks" / Path(name).name
        if not target.exists() or zlib.crc32(target.read_bytes()) != crc:
            raw = fetch(FILES + entry["path"], (offset, offset + 30 + len(name.encode()) + 300 + packed))
            a, b = struct.unpack("<HH", raw[26:30])
            data = raw[30 + a + b:30 + a + b + packed]
            data = zlib.decompress(data, -15) if method == 8 else data
            assert zlib.crc32(data) == crc and len(data) == full, name
            target.write_bytes(data)
        sums[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return Path(entry["path"]).stem, names, sums


def main():
    t = time.time()
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    (OUT / "meta").mkdir(exist_ok=True)
    tree = json.loads(fetch(f"{BASE}/api/datasets/linghs007/Longitudinal-CT/tree/{REVISION}?recursive=true&limit=1000"))
    zips = [x for x in tree if x["path"].startswith("patients/") and x["path"].endswith(".zip")]
    sums = {}
    for name in TABLES:
        target = OUT / "meta" / name
        if not target.exists():
            target.write_bytes(fetch(FILES + name))
        sums[f"meta/{name}"] = hashlib.sha256(target.read_bytes()).hexdigest()
    listing = {}
    with ThreadPoolExecutor(12) as pool:
        for k, (pid, names, own) in enumerate(pool.map(patient, zips), 1):
            listing[pid] = names
            sums |= {f"masks/{n}": s for n, s in own.items()}
            if k % 50 == 0:
                print(f"{k}/{len(zips)} patients, {got / 1e6:.1f} MB read, {time.time() - t:.0f} s", flush=True)
    (OUT / "listing.json").write_text(json.dumps(listing))  # every file's CRC-32, scans included: for the recheck
    (OUT / "sha256.json").write_text(json.dumps(sums, indent=1, sort_keys=True))
    masks = list((OUT / "masks").glob("*.nii.gz"))
    print(f"{len(listing)} patients, {len(masks)} masks, {sum(m.stat().st_size for m in masks) / 1e6:.1f} MB on disk; no scan downloaded")


if __name__ == "__main__":
    main()
