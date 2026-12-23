"""External datasets (training/datasets/PROTOCOL.md): download, count, licence and overlap. No training.

    python training/datasets/audit.py milk_pad     # MILK10k + PAD-UFES-20 (ISIC archive)
    python training/datasets/audit.py scin         # SCIN (Google)
Both are resumable and write into results/datasets_2026-12-24/results.json (one section each).
"""
import hashlib
import io
import json
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "v3"))
sys.path.insert(0, str(REPO / "training" / "datasets"))
from common import META, WORK, Log, eta  # noqa: E402
from fetch import MIN_FREE, DiskGuard, check_space, fetch  # noqa: E402

DATA = REPO / "training" / "data" / "datasets"
OUT = REPO / "results" / "datasets_2026-12-24"
MILK = "https://isic-archive.s3.amazonaws.com/challenges/milk10k"
ARCHIVE = "https://isic-archive.s3.amazonaws.com/images"
SCIN_BUCKET = "dx-scin-public-data"
SCIN_REPO = "https://raw.githubusercontent.com/google-research-datasets/scin/main"


def save(section: str, value: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "results.json"
    r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"protocol": "training/datasets/PROTOCOL.md"}
    r[section] = value
    p.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    write_md(r)


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def serial_hashes(log, state) -> set:
    """MD5 of every v3 serial image on disk; cached and resumable."""
    cache = DATA / "serial_md5.csv"
    paths = [Path(p) for p in pd.read_csv(WORK / "images.csv").path]
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["name", "md5"])
    have = set(done.name)
    todo = [p for p in paths if p.name not in have and p.exists()]
    log(f"hashes: {len(have):,} cached, {len(todo):,} to hash")
    t0, rows = time.time(), []
    with ThreadPoolExecutor(8) as pool:
        for i, (p, h) in enumerate(zip(todo, pool.map(md5_file, todo))):
            rows.append(dict(name=p.name, md5=h))
            if len(rows) >= 2000 or i == len(todo) - 1:
                done = pd.concat([done, pd.DataFrame(rows)])
                done.to_csv(cache, index=False)
                rows = []
            state["line"] = f"hashes: serial images {i + 1:,}/{len(todo):,} | time left {eta(i + 1, len(todo), t0)}"
    return set(done.md5)


def known_ids() -> dict:
    ids = {"v3 serial images": set(pd.read_csv(WORK / "images.csv").isic_id)}
    ids["ISIC 2019 training (image classifier)"] = set(pd.read_csv(META / "ISIC_2019_Training_GroundTruth.csv").image)
    ids["ISIC 2020 training (image classifier)"] = set(pd.read_csv(META / "ISIC_2020_Training_GroundTruth_v2.csv").image_name)
    s3 = REPO / "training" / "data" / "wp3" / "ISIC_2024_Training_GroundTruth.csv"
    if s3.exists():
        ids["SLICE-3D (WP3)"] = set(pd.read_csv(s3).isic_id)
    return ids


def milk_pad(log, state):
    res = {}
    known = known_ids()
    serial = pd.read_csv(WORK / "images.csv")
    meta = pd.read_parquet(META / "ISIC_metadata.parquet")
    hashes = None

    # ---------------- MILK10k
    log.header("MILK10k (ISIC archive challenge files)")
    d = DATA / "milk10k"
    for f in ("MILK10k_Training_GroundTruth.csv", "MILK10k_Training_Metadata.csv", "MILK10k_Training_Supplement.csv",
              "MILK10k_Training_Input.zip"):
        fetch(f"{MILK}/{f}", d / f, log)
    gt = pd.read_csv(d / "MILK10k_Training_GroundTruth.csv")
    md = pd.read_csv(d / "MILK10k_Training_Metadata.csv")
    cls = [c for c in gt.columns if c not in ("lesion_id", "isic_id")]
    dx = gt[cls].idxmax(axis=1).value_counts().to_dict() if cls else {}
    with zipfile.ZipFile(d / "MILK10k_Training_Input.zip") as z:
        names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        state["line"] = "MILK10k: hashing images in the zip"
        milk_md5 = {Path(n).stem: hashlib.md5(z.read(n)).hexdigest() for n in names}
    ids = set(milk_md5)
    hashes = serial_hashes(log, state)
    r = dict(images=len(names), lesions=int(gt.lesion_id.nunique()) if "lesion_id" in gt else None,
             metadata_rows=len(md), metadata_columns=list(md.columns), diagnoses=dx,
             image_types=md.image_type.value_counts().to_dict() if "image_type" in md else None,
             licences=md.copyright_license.value_counts().to_dict() if "copyright_license" in md else
             meta[meta.isic_id.isin(ids)].copyright_license.value_counts().to_dict(),
             attribution=meta[meta.isic_id.isin(ids)].attribution.value_counts().to_dict(),
             overlap_by_isic_id={k: len(ids & v) for k, v in known.items()},
             overlap_by_md5_with_v3_serial_images=len(set(milk_md5.values()) & hashes))
    pids = set(meta[meta.isic_id.isin(ids)].patient_id.dropna())
    lids = set(meta[meta.isic_id.isin(ids)].lesion_id.dropna())
    r["overlap_with_v3_serial_patients"] = len(pids & set(serial.patient_id))
    r["overlap_with_v3_serial_lesions"] = len(lids & set(serial.lesion_id))
    res["MILK10k"] = r
    log(f"MILK10k: {r['images']:,} images; overlap by ID {r['overlap_by_isic_id']}; by MD5 {r['overlap_by_md5_with_v3_serial_images']}")
    save("MILK10k", r)

    # ---------------- PAD-UFES-20
    log.header("PAD-UFES-20 (ISIC archive images)")
    pad = meta[meta.attribution.fillna("").str.startswith("Federal University of Esp")].copy()
    d = DATA / "pad_ufes_20"
    d.mkdir(parents=True, exist_ok=True)
    check_space(d, 2 * 1024 ** 3)
    todo = [i for i in pad.isic_id if not (d / f"{i}.jpg").exists()]
    log(f"PAD-UFES-20: {len(pad):,} images in the ISIC metadata; {len(todo):,} to download")
    failed, t0 = [], time.time()

    def get(i):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{ARCHIVE}/{i}.jpg", timeout=60) as r_:
                    data = r_.read()
                tmp = d / f"{i}.jpg.tmp"
                tmp.write_bytes(data)
                tmp.replace(d / f"{i}.jpg")
                return None
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    return (i, repr(e)[:100])
                time.sleep(2 * (attempt + 1))

    with ThreadPoolExecutor(16) as pool:
        for k, err in enumerate(pool.map(get, todo)):
            if err:
                failed.append(err)
            state["line"] = f"download: PAD-UFES-20 images {k + 1:,}/{len(todo):,} | failed {len(failed)} | time left {eta(k + 1, len(todo), t0)}"
    files = [d / f"{i}.jpg" for i in pad.isic_id if (d / f"{i}.jpg").exists()]
    pad_md5 = {p.stem: md5_file(p) for p in files}
    pids, lids = set(pad.patient_id.dropna()), set(pad.lesion_id.dropna())
    r = dict(images_in_metadata=len(pad), images_downloaded=len(files), download_failures=failed[:20],
             bytes=sum(p.stat().st_size for p in files), patients=len(pids), lesions=len(lids),
             diagnoses={c: pad[c].value_counts().to_dict() for c in ("diagnosis_1", "diagnosis_2", "diagnosis_3") if c in pad},
             image_types=pad.image_type.value_counts().to_dict(), licences=pad.copyright_license.value_counts().to_dict(),
             attribution=pad.attribution.value_counts().to_dict(),
             overlap_by_isic_id={k: len(set(pad.isic_id) & v) for k, v in known.items()} | {"MILK10k": len(set(pad.isic_id) & ids)},
             overlap_by_md5_with_v3_serial_images=len(set(pad_md5.values()) & hashes),
             overlap_by_md5_with_MILK10k=len(set(pad_md5.values()) & set(milk_md5.values())),
             overlap_with_v3_serial_patients=len(pids & set(serial.patient_id)),
             overlap_with_v3_serial_lesions=len(lids & set(serial.lesion_id)))
    log(f"PAD-UFES-20: {len(files):,} images; overlap by ID {r['overlap_by_isic_id']}; by MD5 {r['overlap_by_md5_with_v3_serial_images']}")
    save("PAD_UFES_20", r)


def scin(log, state):
    log.header("SCIN (Google, github.com/google-research-datasets/scin)")
    d = DATA / "scin"
    (d / "images").mkdir(parents=True, exist_ok=True)
    for f in ("LICENSE", "README.md", "dataset_schema.md"):
        try:
            urllib.request.urlretrieve(f"{SCIN_REPO}/{f}", d / f)
        except Exception as e:  # noqa: BLE001
            log(f"SCIN: could not fetch {f}: {e!r}")
    items, tok = [], None
    while True:
        q = {"prefix": "dataset/", "fields": "nextPageToken,items(name,size,md5Hash)", "maxResults": "1000"}
        if tok:
            q["pageToken"] = tok
        page = json.load(urllib.request.urlopen(f"https://storage.googleapis.com/storage/v1/b/{SCIN_BUCKET}/o?" + urllib.parse.urlencode(q), timeout=60))
        items += page.get("items", [])
        tok = page.get("nextPageToken")
        if not tok:
            break
    files = [(it["name"], int(it["size"])) for it in items if not it["name"].endswith("/")]
    dest = lambda n: d / n.removeprefix("dataset/")  # noqa: E731
    todo = [(n, s) for n, s in files if not (dest(n).exists() and dest(n).stat().st_size == s)]
    need = sum(s for _, s in todo)
    log(f"SCIN: {len(files):,} files ({sum(s for _, s in files) / 1e9:.2f} GB); {len(todo):,} to download ({need / 1e9:.2f} GB)")
    check_space(d, need)
    t0, done, lock, failed = time.time(), [0, 0], threading.Lock(), []

    def get(item):
        n, s = item
        p = dest(n)
        p.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://storage.googleapis.com/{SCIN_BUCKET}/{urllib.parse.quote(n)}"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r_:
                    data = r_.read()
                if len(data) != s:
                    raise IOError(f"size {len(data)} != {s}")
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(p)
                with lock:
                    done[0] += 1
                    done[1] += s
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    failed.append((n, repr(e)[:100]))
                time.sleep(2 * (attempt + 1))

    def progress():
        while done[0] < len(todo) and not stop.is_set():
            el = max(time.time() - t0, 1e-6)
            state["line"] = (f"download: SCIN files {done[0]:,}/{len(todo):,} | {done[1] / 1e9:.2f}/{need / 1e9:.2f} GB | "
                             f"{done[1] / el / 1e6:.1f} MB/s | failed {len(failed)} | time left {eta(done[1], need, t0)}")
            if shutil.disk_usage(d).free < MIN_FREE:
                stop.set()
            time.sleep(2)

    stop = threading.Event()
    threading.Thread(target=progress, daemon=True).start()
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda it: None if stop.is_set() else get(it), todo))
    stop.set()
    if shutil.disk_usage(d).free < MIN_FREE:
        raise DiskGuard("SCIN download stopped: less than 10 GB free")
    cases = pd.read_csv(d / "scin_cases.csv")
    labels = pd.read_csv(d / "scin_labels.csv")
    imgs = [p for p in (d / "images").rglob("*") if p.is_file()]
    cond_col = next((c for c in labels.columns if "weighted_skin_condition_label" in c), None)
    conds = {}
    if cond_col:
        import ast
        for v in labels[cond_col].dropna():
            try:
                for k in ast.literal_eval(v):
                    conds[k] = conds.get(k, 0) + 1
            except Exception:  # noqa: BLE001
                pass
    lic = (d / "LICENSE").read_text(encoding="utf-8", errors="replace") if (d / "LICENSE").exists() else None
    r = dict(files_listed=len(files), images_on_disk=len(imgs), image_bytes=sum(p.stat().st_size for p in imgs),
             download_failures=failed[:20], cases=len(cases), label_rows=len(labels),
             condition_column=cond_col, conditions_top40=dict(sorted(conds.items(), key=lambda kv: -kv[1])[:40]),
             conditions_distinct=len(conds), cases_columns=list(cases.columns), labels_columns=list(labels.columns),
             licence_file=lic, source="https://github.com/google-research-datasets/scin ; gs://dx-scin-public-data")
    log(f"SCIN: {len(imgs):,} images, {len(cases):,} cases, {len(conds)} distinct conditions; failures {len(failed)}")
    save("SCIN", r)


def write_md(r):
    L = ["# External datasets: counts, licences and overlap", "", "Protocol: `training/datasets/PROTOCOL.md`. No model was trained or scored.", ""]
    for name in ("MILK10k", "PAD_UFES_20", "SCIN"):
        if name not in r:
            L += [f"## {name}", "", "Not run (see the overnight log).", ""]
            continue
        v = r[name]
        L += [f"## {name}", ""]
        for k, x in v.items():
            if k in ("licence_file", "metadata_columns", "cases_columns", "labels_columns"):
                continue
            L.append(f"- **{k}**: {json.dumps(x, default=str)[:1500]}")
        if v.get("licence_file"):
            L += ["", "Licence file, as published in the repository:", "", "```", v["licence_file"].strip()[:6000], "```"]
        L.append("")
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")


def main():
    which = sys.argv[1]
    log = Log(f"datasets_{which}")
    state = dict(line="starting")
    stop = threading.Event()
    threading.Thread(target=lambda: [log(state["line"]) for _ in iter(lambda: stop.wait(10), True)], daemon=True).start()
    try:
        {"milk_pad": milk_pad, "scin": scin}[which](log, state)
    finally:
        stop.set()


if __name__ == "__main__":
    main()
