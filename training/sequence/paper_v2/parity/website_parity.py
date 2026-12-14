"""Website parity, step 2 (backend/.venv, the website's own environment). Sends the 415 test timelines through the
website: POST /infer of the ml-service (as the backend's worker does), then the backend's apply_safety_wrapper().

The model is chosen with MODEL_VERSION exactly as on the website. Each lesion is also repeated outside the website path
with the evaluation's settings, to show where a difference comes from; those rows ('why') never count as parity:
  eval        1-view outlines, exact months, visits without an outline dropped
  eval_days   the same with whole days, which is all the website stores
  eval_8views 8-view outlines as on the website, exact months

  MODEL_VERSION=v2 backend/.venv/Scripts/python training/sequence/paper_v2/parity/website_parity.py [--procs 8] [--limit N]
"""
import argparse
import hashlib
import importlib
import importlib.util
import io
import json
import logging
import os
import sys
import time
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PARITY = REPO / "training" / "data" / "paper_v2" / "parity"
os.environ.setdefault("MODEL_VERSION", "v2")
os.environ.update(MODEL_ADAPTER="trained", MODEL_DIR="", MODELS_ROOT=str(REPO / "ml_service" / "models"), MODEL_THREADS="1")
START, DAYS_PER_MONTH = date(2020, 1, 1), 30.44
web = {}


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
    from app.services.inference import apply_safety_wrapper

    adapter = importlib.import_module("mlsvc.adapters").get_adapter()
    web.update(client=TestClient(importlib.import_module("mlsvc.main").app), adapter=adapter, output=PredictionOutput, wrap=apply_safety_wrapper,
               tokens=importlib.import_module("mlsvc.longitudinal.tokens"), decision=importlib.import_module("mlsvc.longitudinal.decision"),
               model=SimpleNamespace(name=adapter.name, version=adapter.version, is_mock=False))


def by_hand(analyses, months):
    """The sequence model on given analyses, without any photo or outline check."""
    import numpy as np

    T, a, base = web["tokens"], web["adapter"], analyses[0]
    same = np.array([[1, 0, 0], [0, 1, 0]], float)
    feats = [T.measure(x.frame, x.mask, same if x is base else T.align(base.frame, base.mask, x.frame, x.mask)[0]) for x in analyses]
    keep = [k for k, f in enumerate(feats) if f is not None]
    if len(keep) < 2:
        return None
    p = np.array([a.vision.melanoma_probability(analyses[k].seq_logits) for k in keep]).clip(1e-5, 1 - 1e-5)
    d, _ = a.sequence.predict(np.stack([analyses[k].seq_embedding for k in keep]), np.log(p / (1 - p)), np.stack([feats[k] for k in keep]),
                              np.asarray(months, float)[keep] - months[keep[0]])
    return dict(risk=d.risk, category=d.category, reasons=d.reasons)


def lesion(image_id):
    import numpy as np
    from PIL import Image

    z = np.load(PARITY / "photos" / f"{image_id}.npz")
    photos, months = z["photos"], z["months"] - z["months"][0]
    days, visits, files = [round(m * DAYS_PER_MONTH) for m in months], [], []
    for k, (photo, day) in enumerate(zip(photos, days)):
        buf = io.BytesIO()
        Image.fromarray(photo).save(buf, "PNG")  # lossless
        visits.append({"visit_id": f"v{k}", "visit_date": str(START + timedelta(days=day)), "days_since_baseline": day,
                       "images": [{"image_id": f"i{k}", "modality": "dermoscopic", "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}]})
        files.append((f"i{k}", (f"i{k}.png", buf.getvalue(), "image/png")))
    r = web["client"].post("/infer", data={"payload": json.dumps({"lesion_ref": "PARITY", "visits": visits, "clinical": {}})}, files=files)
    assert r.status_code == 200, r.text
    out = web["output"].model_validate(r.json())
    safe = web["wrap"](out, None, model=web["model"], visit_count=len(visits), confirmed_image_ids=set())
    vision = web["adapter"].vision
    one, eight = [vision.analyse(p, views=1) for p in photos], [web["adapter"]._analyse(p) for p in photos]
    web["adapter"]._cache.clear()  # memory only; the next lesion has other photos
    return dict(image_id=image_id, risk=safe.risk_score, category=safe.risk_category, referral=safe.referral_flag, reasons=safe.reason_codes,
                model=f"{out.model_name} {out.model_version}", confidence=[i.mask_confidence for i in out.images],
                p_mel=[vision.melanoma_probability(a.seq_logits) for a in one],
                ood_2views=[vision.ood_distance(a.embedding) for a in one], ood_8views=[vision.ood_distance(a.embedding) for a in eight],
                why={"eval": by_hand(one, months), "eval_days": by_hand(one, np.array(days) / DAYS_PER_MONTH), "eval_8views": by_hand(eight, months)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    version = os.environ["MODEL_VERSION"]
    ids = [r["image_id"] for r in json.loads((PARITY / "reference.json").read_text(encoding="utf-8"))[version]][:args.limit]
    part = PARITY / f"website_{version}{'_try' if args.limit else ''}.jsonl"  # one line per lesion, so a stopped run resumes
    done = {json.loads(line)["image_id"] for line in part.read_text(encoding="utf-8").splitlines()} if part.exists() else set()
    todo, t0 = [i for i in ids if i not in done], time.time()
    with Pool(args.procs, initializer=start) as pool, part.open("a", encoding="utf-8") as f:
        for k, row in enumerate(pool.imap(lesion, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"{version}: {len(done) + k}/{len(ids)} lesions, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
