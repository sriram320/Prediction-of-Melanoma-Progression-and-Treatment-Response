"""WP5 (training/wp5/PROTOCOL.md): the development-half images through v2 as the website runs it.

    backend\\.venv\\Scripts\\python.exe training\\wp5\\check.py [--procs 4]

Stage 1: upload cleaning, decoding, v2 analysis and per-image checks for every development image (30 also checked
against a full /infer call plus the backend's safety wrapper). Stage 2: SCIN development images that pass the
unfamiliar-image check, as two-visit lesions through /infer and the wrapper. Resumable; test rows are refused.
"""
import argparse
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import logging
import os
import sys
import time
import zipfile
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "training" / "data" / "wp5"
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                  MODEL_ADAPTER="trained", MODEL_VERSION="v2", MODEL_DIR="", MODELS_ROOT=str(REPO / "ml_service" / "models"),
                  MODEL_THREADS="1")
START, TAU_SEG = date(2020, 1, 1), 0.85
web, ZIPS = {}, {}


def start():
    """The ml-service as package `mlsvc` and the backend as `app` (as in the parity run and backend/tests)."""
    import cv2
    from types import SimpleNamespace

    cv2.setNumThreads(1)
    logging.disable(logging.INFO)
    folder = REPO / "ml_service" / "app"
    spec = importlib.util.spec_from_file_location("mlsvc", folder / "__init__.py", submodule_search_locations=[str(folder)])
    sys.modules["mlsvc"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["mlsvc"])
    sys.path.insert(0, str(REPO / "backend"))
    os.chdir(REPO / "backend")
    from fastapi.testclient import TestClient
    from app.schemas.inference import PredictionOutput
    from app.services import imaging
    from app.services.inference import apply_safety_wrapper

    adapter = importlib.import_module("mlsvc.adapters").get_adapter()
    assert adapter.version == "v2", adapter.version
    web.update(client=TestClient(importlib.import_module("mlsvc.main").app), adapter=adapter, output=PredictionOutput,
               wrap=apply_safety_wrapper, imaging=imaging, decode=importlib.import_module("mlsvc.main")._decode,
               model=SimpleNamespace(name=adapter.name, version=adapter.version, is_mock=False))


def read(path: str) -> bytes:
    if "::" in path:
        z, n = path.split("::")
        if z not in ZIPS:
            ZIPS[z] = zipfile.ZipFile(z)
        return ZIPS[z].read(n)
    return Path(path).read_bytes()


def upload(raw: bytes):
    """What the website stores: the backend's cleaned re-save (and its mime type)."""
    im = web["imaging"]
    p = im.prepare_scan(raw, im.sniff_mime(raw))
    return p.data, p.mime


def infer(files, days, modality="dermoscopic"):
    visits, parts = [], []
    for k, ((data, mime), day) in enumerate(zip(files, days)):
        visits.append({"visit_id": f"v{k}", "visit_date": str(START + timedelta(days=day)), "days_since_baseline": day,
                       "images": [{"image_id": f"i{k}", "modality": modality, "sha256": hashlib.sha256(data).hexdigest()}]})
        parts.append((f"i{k}", (f"i{k}", data, mime)))
    r = web["client"].post("/infer", data={"payload": json.dumps({"lesion_ref": "WP5", "visits": visits, "clinical": {}})}, files=parts)
    assert r.status_code == 200, r.text[:500]
    out = web["output"].model_validate(r.json())
    return web["wrap"](out, None, model=web["model"], visit_count=len(visits), confirmed_image_ids=set())


def single(row):
    """One image as one upload: the website's per-image measurements and reasons. Returns (row, stored upload)."""
    key = f"{row['set']}|{row['name']}|{row['case']}"
    try:
        data, mime = upload(read(row["path"]))
    except Exception as e:  # noqa: BLE001 - a rejected upload is a result
        return dict(key=key, upload_error=repr(e)[:200]), None
    a = web["adapter"]
    an = a._analyse(web["decode"](data))
    reasons = a._image_reasons(an, "dermoscopic")
    found = bool(an.mask.sum() >= 30)
    conf = round(float(an.mask_confidence), 4) if found else 0.0
    if conf < TAU_SEG and "segmentation_low_confidence" not in reasons:
        reasons = reasons + ["segmentation_low_confidence"]
    dist = float(a.vision.ood_distance(an.embedding))
    out = dict(key=key, distance=dist, unfamiliar=bool(dist > a.vision.tau_ood), found=found, confidence=conf, reasons=reasons,
               low_quality="low_image_quality" in reasons, outline=bool(conf < TAU_SEG or not found))
    if row.get("check_full"):
        full = infer([(data, mime)], [0])
        if set(full.reason_codes) != set(reasons):
            out["mismatch"] = dict(full=full.reason_codes, mine=reasons)
        a._cache.clear()
        clinical = infer([(data, mime)], [0], "clinical_photo")
        out["clinical_label_rejected"] = "out_of_distribution" in clinical.reason_codes
    return out, (data, mime)


def two_visits(first, second):
    """Two stored uploads, 6 months apart, through /infer and the safety wrapper."""
    if first[0] == second[0]:
        return dict(duplicate=True)
    safe = infer([first, second], [0, 182])
    return dict(category=safe.risk_category, referral=safe.referral_flag, reasons=safe.reason_codes, risk=safe.risk_score)


def item(job):
    """One SCIN case (all its images, then two-visit test A and near-copy test B) or one accept-set image."""
    from PIL import Image

    rows = job["rows"]
    singles = [single(r) for r in rows]
    out = dict(key=job["key"], images=[s[0] for s in singles])
    if rows[0]["set"] == "scin":
        passing = [s[1] is not None and s[0]["unfamiliar"] is False for s in singles]
        if len(rows) >= 2 and passing[0] and passing[1] and rows[0]["path"] != rows[1]["path"]:
            out["A"] = two_visits(singles[0][1], singles[1][1])
        for (res, stored), ok in zip(singles, passing):
            if ok:   # near-copy: the same stored picture saved again as JPEG 90, then uploaded as visit 2
                buf = io.BytesIO()
                with Image.open(io.BytesIO(stored[0])) as im:
                    im.convert("RGB").save(buf, "JPEG", quality=90)
                res["B"] = two_visits(stored, upload(buf.getvalue()))
    web["adapter"]._cache.clear()
    return out


def run(jobs, out_path, procs, say):
    done = set()
    if out_path.exists():
        done = {json.loads(x)["key"] for x in out_path.read_text(encoding="utf-8").splitlines() if x}
    todo = [j for j in jobs if j["key"] not in done]
    n_img, done_img = sum(len(j["rows"]) for j in jobs), sum(len(j["rows"]) for j in jobs if j["key"] in done)
    say(f"{n_img:,} images in {len(jobs):,} items; {done_img:,} images already done; {procs} processes")
    t0, last, n = time.time(), 0.0, 0
    size = {j["key"]: len(j["rows"]) for j in todo}
    passed = 0
    if todo:
        with Pool(procs, initializer=start, maxtasksperchild=200) as pool, open(out_path, "a", encoding="utf-8") as f:
            for r in pool.imap_unordered(item, todo):
                f.write(json.dumps(r) + "\n")
                f.flush()
                n += size[r["key"]]
                passed += sum("B" in i for i in r["images"])
                for i in r["images"]:
                    if "mismatch" in i:
                        say(f"STOPPED: the per-image reasons differ from the website's: {i['key']} {i['mismatch']}")
                        pool.terminate()
                        sys.exit(1)
                if time.time() - last >= 10 or n == n_img - done_img:
                    el = time.time() - t0
                    left = el / n * (n_img - done_img - n)
                    say(f"images {done_img + n:,}/{n_img:,} | {n / el:.2f}/s | SCIN images past the unfamiliar check so far: {passed:,} | "
                        f"time left {int(left // 3600)}h {int(left % 3600 // 60):02d}m")
                    last = time.time()
    say("finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    log = open(REPO / "training" / "data" / "logs" / f"wp5_{time.strftime('%Y%m%d_%H%M%S')}.log", "a", encoding="utf-8")

    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    with open(WORK / "sample.csv", newline="", encoding="utf-8") as f:
        sample = list(csv.DictReader(f))
    assert all(r["half"] == "dev" for r in sample), "a test-half image is in the sample"
    key = lambda r: f"{r['set']}|{r['name']}|{r['case']}"  # noqa: E731
    out_path = WORK / "results_sample.jsonl"
    saved = {}
    if (WORK / "results.jsonl").exists():   # items finished before amendment 1
        for line in (WORK / "results.jsonl").read_text(encoding="utf-8").splitlines():
            saved.update({i["key"]: i for i in json.loads(line)["images"]})
    have = set()
    if out_path.exists():
        have = {json.loads(x)["key"] for x in out_path.read_text(encoding="utf-8").splitlines() if x}
    reuse = [r for r in sample if key(r) in saved and key(r) not in have]
    with open(out_path, "a", encoding="utf-8") as f:
        for r in reuse:
            f.write(json.dumps(dict(key=key(r), images=[saved[key(r)]], reused=True)) + "\n")
    ordered = sorted(sample, key=lambda r: hashlib.md5(("wp5chk:" + r["name"]).encode()).hexdigest())
    for s in ("scin", "serial", "milk"):
        for r in [x for x in ordered if x["set"] == s and key(x) not in saved][:10]:
            r["check_full"] = True
    jobs = [dict(key=key(r), rows=[r]) for r in ordered]
    counts = ", ".join(s + " " + format(sum(r["set"] == s for r in sample), ",") for s in ("scin", "serial", "milk"))
    say(f"sample of the development half: {len(sample):,} images ({counts}); {len(reuse)} saved results reused; "
        "the test half is not read")
    out = out_path
    run(jobs, out, args.procs, say)
    images = [i for line in out.read_text(encoding="utf-8").splitlines() for i in json.loads(line)["images"]]
    checks = [r for r in images if "clinical_label_rejected" in r]
    say(f"full-path check: {len(checks)} images matched /infer plus the safety wrapper; "
        f"clinical-labelled rejected {sum(r['clinical_label_rejected'] for r in checks)}/{len(checks)}")
    say("ALL DONE")


if __name__ == "__main__":
    main()
