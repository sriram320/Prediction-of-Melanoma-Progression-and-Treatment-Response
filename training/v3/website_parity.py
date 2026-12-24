"""Do the website's v3 results match the stored test scores? (results/v3_2026-12-23/test_scores.csv)

    backend\\.venv\\Scripts\\python.exe training\\v3\\website_parity.py [--procs 4]

Sample, fixed before the first run: all 20 test melanomas and 30 benign test lesions (numpy default_rng(0)). Nothing is
fitted or chosen; the frozen model is only run again. Every lesion goes through POST /infer and the backend's safety wrapper:
  original   the archive files as they are, rejector off: must equal the stored scores
  website    the files after the backend's upload cleaning (saved again, EXIF removed), rejector on: what a user would see
"""
import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import sys
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STORED, IMAGES = REPO / "results" / "v3_2026-12-23" / "test_scores.csv", REPO / "training" / "data" / "v3" / "images.csv"
OUT = REPO / "results" / "v3_2026-12-23" / "website_parity.json"
CATEGORY = {"routine": "routine_monitoring", "shortened": "shortened_interval", "specialist": "specialist_referral", "no category": None}
REASON = {"no_lesion_found": "segmentation_low_confidence", "outline_low_confidence": "segmentation_low_confidence"}
os.environ.update(MODEL_ADAPTER="trained", MODEL_VERSION="v3", MODEL_DIR="", MODELS_ROOT=str(REPO / "ml_service" / "models"), MODEL_THREADS="1")
web = {}


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample() -> list[dict]:
    d = rows(STORED)
    benign = sorted((r for r in d if r["label"] == "0"), key=lambda r: r["lesion_id"])
    pick = np.random.default_rng(0).choice(len(benign), 30, replace=False)
    out = [r for r in d if r["label"] == "1"] + [benign[i] for i in sorted(pick)]
    files = {}
    for r in rows(IMAGES):
        if r["used_by_v3"] == "True":
            files.setdefault(r["lesion_id"], []).append((int(float(r["day"])), r["path"]))
    return [dict(r, files=sorted(files[r["lesion_id"]])) for r in out]


def start():
    """The ml-service as package `mlsvc` and the backend as `app`, as in backend/tests/conftest.py."""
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

    a = importlib.import_module("mlsvc.adapters").get_adapter()
    assert a.version == "v3" and not a.is_mock
    web.update(client=TestClient(importlib.import_module("mlsvc.main").app), adapter=a, output=PredictionOutput, imaging=imaging,
               wrap=apply_safety_wrapper, model=SimpleNamespace(name=a.name, version=a.version, is_mock=False), rejector=a.rejector)


def infer(files):
    visits, parts, first = [], [], files[0][0]
    for k, (day, data, mime) in enumerate(files):
        visits.append({"visit_id": f"v{k}", "visit_date": str(date(2020, 1, 1) + timedelta(days=day - first)), "days_since_baseline": day - first,
                       "images": [{"image_id": f"i{k}", "modality": "dermoscopic", "sha256": hashlib.sha256(data).hexdigest()}]})
        parts.append((f"i{k}", (f"i{k}", data, mime)))
    r = web["client"].post("/infer", data={"payload": json.dumps({"lesion_ref": "PARITY", "visits": visits, "clinical": {}})}, files=parts)
    assert r.status_code == 200, r.text[:300]
    s = web["wrap"](web["output"].model_validate(r.json()), None, model=web["model"], visit_count=len(visits), confirmed_image_ids=set())
    return dict(risk=s.risk_score, category=s.risk_category, reasons=sorted(s.reason_codes))


def lesion(r, website=True):
    raw = [(day, Path(p).read_bytes(), "image/jpeg") for day, p in r["files"]]
    web["adapter"].rejector = type("Off", (), {"rejects": staticmethod(lambda e: False)})()
    out = dict(lesion_id=r["lesion_id"], label=int(r["label"]), original=infer(raw))
    web["adapter"].rejector = web["rejector"]
    if website:
        im = web["imaging"]
        clean = [im.prepare_scan(data, im.sniff_mime(data)) for _, data, _ in raw]
        out["website"] = infer([(day, c.data, c.mime) for (day, _, _), c in zip(raw, clean)])
    out["stored"] = dict(risk=float(r["risk"]) if r["risk"] else None, category=CATEGORY[r["outcome"]],
                         reasons=sorted({REASON.get(x, x) for x in r["reasons"].split(";") if x}))
    return out


def same(a, b) -> bool:
    """Same score to the 6 decimals the service returns, same category, same reasons."""
    close = (a["risk"] is None) == (b["risk"] is None) and (a["risk"] is None or abs(a["risk"] - b["risk"]) < 1e-6)
    return close and a["category"] == b["category"] and a["reasons"] == b["reasons"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    todo = sorted(sample(), key=lambda r: -len(r["files"]))
    print(f"{len(todo)} lesions, {sum(len(r['files']) for r in todo)} photos", flush=True)
    done = []
    with Pool(ap.parse_args().procs, initializer=start) as pool:
        for d in pool.imap_unordered(lesion, todo):
            done.append(d)
            if len(done) % 5 == 0:
                print(f"{len(done)}/{len(todo)}", flush=True)
    done.sort(key=lambda d: d["lesion_id"])
    refused = [d for d in done if d["website"]["reasons"] == ["not_dermoscopy"]]
    passed = [d for d in done if d not in refused]
    gap = lambda k, ds: max((abs(d[k]["risk"] - d["stored"]["risk"]) for d in ds if d[k]["risk"] is not None and d["stored"]["risk"] is not None), default=0.0)  # noqa: E731
    res = dict(sample="all 20 test melanomas and 30 benign test lesions, seed 0", lesions=len(done), photos=sum(len(r["files"]) for r in todo),
               original_same_score_category_and_reasons=sum(same(d["original"], d["stored"]) for d in done), original_largest_score_difference=gap("original", done),
               website_refused_by_rejector=len(refused), website_not_refused=len(passed),
               website_same_category=sum(d["website"]["category"] == d["stored"]["category"] for d in passed),
               website_same_reasons=sum(d["website"]["reasons"] == d["stored"]["reasons"] for d in passed), website_largest_score_difference=gap("website", passed),
               differing=[d for d in done if not same(d["original"], d["stored"]) or d["website"]["category"] != d["stored"]["category"] or d["website"]["reasons"] != d["stored"]["reasons"]])
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
