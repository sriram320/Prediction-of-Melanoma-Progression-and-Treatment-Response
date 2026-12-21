"""Measures every visit of real serial lesions for the real-data model (train.py).

Sets (both from the public ISIC archive, see vyshnavi/training/temporal/isic_serial.py):
  test   the 634 lesions of the first real evaluation (no image seen by any model)
  train  serial lesions of OTHER patients: all melanomas + a random sample of benign lesions. Their images may have
         been used to train the image classifier, so its melanoma probability is optimistic on them; the test set
         is clean, which keeps the final numbers honest.

Per visit (production image models, one outline view): melanoma probability, the sequence embedding, image
quality, the scale-free measurements of features.py taken on a lesion-centred crop, and the change since the first
and the previous visit after lesion-centred alignment (align.py).

  python vyshnavi/real_followup/extract.py --set test  --procs 4
  python vyshnavi/real_followup/extract.py --set train --benign 1500 --procs 4
Output: training/data/real_followup/<set>.pkl (git-ignored)
"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "ml_service"))
sys.path.insert(0, str(REPO / "vyshnavi"))
sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "temporal"))
from real_followup.align import align, crop_lesion, structure_change  # noqa: E402

WORK = REPO / "training" / "data" / "real_followup"
SERIAL = REPO / "training" / "data" / "isic_serial"
MODEL = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v2"
DRAFT = 1500
_V = None


def _init():
    global _V
    cv2.setNumThreads(1)
    from app.longitudinal.vision import Vision
    _V = Vision(MODEL, threads=1)


def load(path):
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (DRAFT, DRAFT))
    return np.asarray(im.convert("RGB"))


def visit(path):
    from app.longitudinal.features import describe
    rgb = load(path)
    a = _V.analyse(rgb, views=1)
    h, w = rgb.shape[:2]
    mask = (cv2.warpAffine(a.mask * 255, cv2.invertAffineTransform(a.to_frame), (w, h), flags=cv2.INTER_LINEAR) > 127)
    crop = crop_lesion(rgb, mask.astype(np.uint8))
    feats = describe(crop.rgb, crop.mask) if crop is not None else None
    return dict(p_mel=_V.melanoma_probability(a.seq_logits), emb=a.seq_embedding.astype(np.float32),
                sharpness=a.sharpness, glare=a.glare, ood=_V.ood_distance(a.embedding), found=crop is not None,
                area_frac=crop.area_frac if crop else np.nan, feats=feats), crop


def lesion(job):
    lid, rows = job
    rows = rows.sort_values("days_since_first")
    by_day = rows.groupby("days_since_first", sort=True).image_path.first()  # one image per visit
    visits, crops = [], []
    for day, path in by_day.items():
        try:
            v, c = visit(path)
        except Exception as e:  # noqa: BLE001
            v, c = dict(found=False, error=repr(e)), None
        v["day"] = int(day)
        visits.append(v)
        crops.append(c)
    for k, v in enumerate(visits):
        for name, j in (("base", 0), ("prev", k - 1)):
            if k > 0 and crops[k] is not None and crops[j] is not None:
                v[f"change_{name}"] = structure_change(crops[j], crops[k], align(crops[j], crops[k]))
    return dict(lesion_id=lid, participant_id=str(rows.participant_id.iloc[0]), label=rows.label.iloc[0],
                diagnosis=str(rows.diagnosis.iloc[0]), visits=visits)


def train_manifest(n_benign: int, seed: int = 0) -> pd.DataFrame:
    """Serial lesions of patients who are not in the test set."""
    from isic_serial import fetch
    meta = pd.read_parquet(SERIAL / "meta" / "ISIC_metadata.parquet")
    test = pd.read_csv(SERIAL / "manifest.csv")
    d = meta[meta.lesion_id.notna() & meta.acquisition_day.notna() & (meta.image_type == "dermoscopic")]
    days = d.groupby("lesion_id").acquisition_day.nunique()
    d = d[d.lesion_id.isin(days[days >= 2].index) & ~d.patient_id.isin(set(test.participant_id))
          & ~d.lesion_id.isin(set(test.lesion_id))].copy()
    dx3 = d.diagnosis_3.fillna("").str.lower()
    d["label"] = np.nan
    d.loc[d.diagnosis_1.eq("Benign"), "label"] = 0
    d.loc[dx3.str.contains("melanoma") & ~dx3.str.contains("atypical"), "label"] = 1
    lab = d.groupby("lesion_id").label.max()
    keep = set(lab[lab == 1].index) | set(lab[lab == 0].sample(frac=1, random_state=seed).index[:n_benign])
    d = d[d.lesion_id.isin(keep)]
    d["label"] = d.lesion_id.map(lab)
    img = SERIAL / "images"
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: fetch(f"images/{i}.jpg", img / f"{i}.jpg"), d.isic_id))
    print(f"train: {d.lesion_id.nunique()} lesions ({int((lab.reindex(list(keep)) == 1).sum())} melanomas), "
          f"{d.patient_id.nunique()} patients, {len(d)} images", flush=True)
    return pd.DataFrame(dict(participant_id=d.patient_id.fillna(d.lesion_id), lesion_id=d.lesion_id,
                             image_path=[str(img / f"{i}.jpg") for i in d.isic_id], days_since_first=d.acquisition_day,
                             label=d.label, diagnosis=d.diagnosis_3.fillna(d.diagnosis_1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["train", "test"], required=True)
    ap.add_argument("--benign", type=int, default=1500)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    man = train_manifest(a.benign) if a.set == "train" else pd.read_csv(SERIAL / "manifest.csv")
    jobs = list(man.groupby("lesion_id", sort=False))
    if a.limit:
        jobs = jobs[:a.limit]
    parts = WORK / f"parts_{a.set}"
    parts.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (parts / f"{j[0]}.pkl").exists()]
    print(f"{len(jobs)} lesions, {len(todo)} to measure", flush=True)
    with Pool(a.procs, initializer=_init) as pool:
        for n, rec in enumerate(pool.imap_unordered(lesion, todo, chunksize=2)):
            (parts / f"{rec['lesion_id']}.pkl").write_bytes(pickle.dumps(rec))
            if n % 50 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    recs = [pickle.loads((parts / f"{j[0]}.pkl").read_bytes()) for j in jobs]
    (WORK / f"{a.set}.pkl").write_bytes(pickle.dumps(recs))
    print(f"wrote {len(recs)} lesions -> {WORK / (a.set + '.pkl')}")


if __name__ == "__main__":
    main()
