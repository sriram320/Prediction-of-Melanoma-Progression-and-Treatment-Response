"""Step 3b. Simulates follow-up visits for every lesion and runs the production image pipeline on each visit.

There is no public serial dermoscopy data yet, so, as in Week 7, a real image is the LATEST visit and earlier visits
are generated backwards in time with the team's simulator (training/melanotrack_ml/src/simulate.py). Changes from
Week 7, so that the task is closer to real follow-up:
  * visits are 2.5-9 months apart (Week 7: always 6) and the amount of growth follows the elapsed time;
  * a quarter of the benign lesions that do not progress grow slowly and evenly (5-25 % area per 18 months, no colour
    change), as ordinary naevi do, so that growth alone does not mean progression.
Each lesion gets two versions: 'prog' (uneven growth of 30-100 % area per 18 months + colour change) and 'calm'.
Every visit gets its own camera position, lighting, blur and noise, then: U-Net outline -> alignment to the first
visit -> 29 measurements -> EfficientNet embedding, with the same code as the ml-service (app/longitudinal).

Output: WORK/visits.npz (resumes from WORK/parts/ if interrupted)
"""
import argparse
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_k, "1")

import pickle
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from common import IMG, MASK, MODEL_DIR, SIZE, WORK

N_VISITS = 5
PARTS = WORK / "parts"
_vision = None


def _init():
    global _vision
    cv2.setNumThreads(1)
    from app.longitudinal.vision import Vision
    _vision = Vision(MODEL_DIR, threads=1)


def sequence_params(rng, version, melanoma):
    months = np.concatenate([[0.0], np.cumsum(rng.uniform(2.5, 9.0, N_VISITS - 1))])
    p = dict(months=months, kind="stable", g18=1.0, asym=0.0, phi0=float(rng.uniform(0, 2 * np.pi)), colour=0.0)
    if version == "prog":
        p.update(kind="prog", g18=float(rng.uniform(1.3, 2.0)), asym=float(rng.uniform(0.2, 0.8)),
                 colour=float(rng.uniform(0.3, 0.9)))
    elif not melanoma and rng.random() < 0.25:
        p.update(kind="benign_growth", g18=float(rng.uniform(1.05, 1.25)))
    p["growth"] = 1 + (p["g18"] - 1) * months[-1] / 18  # total area factor over the whole follow-up
    return p


def simulate(img, mask, p, rng):
    from simulate import apply_camera, camera_matrix, colour_regress, photometric, radial_deform, random_camera
    total = p["months"][-1]
    for t, month in enumerate(p["months"]):
        frac = month / total
        rel = (1 + (p["growth"] - 1) * frac) / p["growth"]
        if p["kind"] != "prog":
            rel *= float(1 + rng.normal(0, 0.03))  # natural variation (hydration, stretch)
        v_img, v_mask = radial_deform(img, mask, rel, p["asym"], p["phi0"]) if abs(rel - 1) > 1e-3 else (img, mask)
        if p["colour"] > 0:
            # colour also changes with time: the full change for 18 months of follow-up, less for a shorter one
            v_img = colour_regress(v_img, v_mask, min(1.0, p["colour"] * min(total / 18, 1.2)) * (1 - frac))
        cam = random_camera(rng, shift=16 * SIZE / 256)
        c = camera_matrix(cam["theta"], cam["scale"], cam["tx"], cam["ty"], size=SIZE)
        a_img, a_mask = apply_camera(v_img, v_mask, c)
        yield dict(t=t, month=float(month), img=photometric(a_img, rng), true_mask=a_mask, rel_area=float(rel))


def source_mask(row, img):
    """Expert outline where one exists (ISIC 2017), else the U-Net's if its 8 views agree."""
    path = MASK / f"{row['image_id']}.png"
    if path.exists():
        m = (np.asarray(Image.open(path)) > 127).astype(np.uint8)
    else:
        m, conf = _vision.segment(img, np.array([[1.0, 0, 0], [0, 1.0, 0]]), views=8)
        if conf < 0.85:
            return None
    return m if 0.005 < m.mean() < 0.65 else None


def run(row):
    from app.longitudinal.tokens import align, measure
    img = np.asarray(Image.open(IMG / f"{row['image_id']}.jpg").convert("RGB"))
    mask = source_mask(row, img)
    if mask is None:
        return []
    out = []
    for version in ("prog", "calm"):
        rng = np.random.default_rng(zlib.crc32(f"{row['image_id']}|{version}|s3".encode()))
        p = sequence_params(rng, version, row["melanoma"])
        base = None
        for v in simulate(img, mask, p, rng):
            a = _vision.analyse(v["img"], views=1)
            if base is None:
                base, (matrix, ok, q) = a, (np.array([[1, 0, 0], [0, 1, 0]], float), True, 1.0)
            else:
                matrix, ok, q = align(base.frame, base.mask, a.frame, a.mask)
            f = measure(a.frame, a.mask, matrix)
            inter, total = np.logical_and(a.mask, v["true_mask"]).sum(), a.mask.sum() + v["true_mask"].sum()
            out.append(dict(
                image_id=row["image_id"], source=row["source"], group=row["group"], split=row["split"],
                melanoma=row["melanoma"], version=version, kind=p["kind"], growth18=p["g18"], t=v["t"], month=v["month"],
                rel_area=v["rel_area"], dice=2 * inter / max(total, 1), reg_ok=ok, reg_q=q, measured=f is not None,
                feats=f if f is not None else np.full(29, np.nan, np.float32), emb=a.seq_embedding.astype(np.float32),
                p_mel=_vision.melanoma_probability(a.seq_logits), sharpness=a.sharpness, glare=a.glare,
                ood=_vision.ood_distance(a.embedding)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--limit", type=int, default=0, help="lesions per split, to try the script")
    args = ap.parse_args()
    index = pd.read_csv(WORK / "index.csv")
    index = index[[(IMG / f"{i}.jpg").exists() for i in index.image_id]]
    if args.limit:
        index = index.groupby("split").head(args.limit)
    parts_dir = PARTS if not args.limit else WORK / "parts_try"
    parts_dir.mkdir(parents=True, exist_ok=True)
    rows = index.to_dict("records")
    chunks = [(k, rows[k:k + 48]) for k in range(0, len(rows), 48)]
    t0, done = time.time(), 0
    with Pool(args.procs, initializer=_init) as pool:
        for k, chunk in chunks:
            part = parts_dir / f"{k:05d}.pkl"
            if not part.exists():
                res = [r for lesion in pool.imap_unordered(run, chunk) for r in lesion]
                tmp = part.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(res))
                tmp.replace(part)
                done += len(chunk)
                print(f"{k + len(chunk)}/{len(rows)} lesions, {time.time() - t0:.0f} s", flush=True)
    visits = [r for k, _ in chunks for r in pickle.loads((parts_dir / f"{k:05d}.pkl").read_bytes())]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("feats", "emb")} for r in visits])
    out = WORK / ("visits.npz" if not args.limit else "visits_try.npz")
    np.savez_compressed(out, feats=np.stack([r["feats"] for r in visits]), emb=np.stack([r["emb"] for r in visits]),
                        **{c: df[c].to_numpy(dtype=None if df[c].dtype != object else str) for c in df.columns})
    print(df.groupby("split").image_id.nunique().to_dict(), "lesions kept of", index.groupby("split").size().to_dict())
    print(df.groupby("kind")[["dice", "reg_ok", "measured"]].mean().round(3))
