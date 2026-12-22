"""Measures every serial lesion for model v3 (training/v3/PROTOCOL.md, section c). Resumable.

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/measure.py [--procs 4]

Per lesion, with Vyshnavi's code imported unchanged from vyshnavi/real_followup/extract.py (`lesion`, `visit`,
`load`): one image per day (the smallest ISIC id), the v2 image models with ONE view, her lesion-centred alignment
to the first and to the previous visit, and the scale-free measurements.

Calibration and test lesions also get the 8-view analysis that only feeds the safety checks of section (f), the same
quantities v2 uses: sharpness and glare, the unfamiliar-image distance on the 8-view embedding, the outline area
(no lesion found) and the agreement of the 8 outlines (outline confidence).

Each lesion is written to training/data/v3/parts/<lesion_id>.pkl when finished; running the same command again
skips finished lesions. Lesions whose images are not all downloaded are skipped and counted. Order: test,
calibration, then training lesions. Prints a progress line every 10 s; the same lines go to training/data/logs/.
"""
import argparse
import os
import pickle
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, WORK, Log, eta  # noqa: E402

sys.path.insert(0, str(REPO / "vyshnavi"))
sys.path.insert(0, str(REPO / "ml_service"))
PARTS = WORK / "parts"
SAFETY_SPLITS = {"calibration", "test"}
_X = None


def _init():
    global _X
    from real_followup import extract  # Vyshnavi's extractor, imported, not copied or changed
    extract._init()
    _X = extract


def safety_8view(path: str) -> dict:
    rgb = _X.load(path)
    a = _X._V.analyse(rgb, views=8)
    return dict(sharpness8=float(a.sharpness), glare8=float(a.glare), ood8=float(_X._V.ood_distance(a.embedding)),
                mask_area8=int(a.mask.sum()), mask_conf8=None if a.mask_confidence is None else float(a.mask_confidence))


def work(job):
    lid, rows, split = job
    try:
        rec = _X.lesion((lid, rows))
        if split in SAFETY_SPLITS:
            paths = rows.sort_values("days_since_first").groupby("days_since_first", sort=True).image_path.first()
            for v, path in zip(rec["visits"], paths):
                try:
                    v.update(safety_8view(path))
                except Exception as e:  # noqa: BLE001
                    v["safety_error"] = repr(e)
        rec["split"] = split
        failed_visits = sum(1 for v in rec["visits"] if "error" in v or "safety_error" in v)
    except Exception as e:  # noqa: BLE001
        rec, failed_visits = dict(lesion_id=lid, split=split, error=repr(e), visits=[]), -1
    (PARTS / f"{lid}.pkl").write_bytes(pickle.dumps(rec))
    return lid, failed_visits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    log = Log("measure")
    log.header("STEP 2 of 2: MEASURE every serial lesion (resumable)")
    PARTS.mkdir(parents=True, exist_ok=True)
    img = pd.read_csv(WORK / "images.csv")
    img = img[img.used_by_v3]
    order = {"test": 0, "calibration": 1, "train": 2}
    jobs, waiting = [], 0
    for lid, g in sorted(img.groupby("lesion_id"), key=lambda kv: (order[kv[1].split.iloc[0]], kv[0])):
        if (PARTS / f"{lid}.pkl").exists():
            continue
        if not all(Path(p).exists() for p in g.path):
            waiting += 1
            continue
        rows = pd.DataFrame(dict(participant_id=g.patient_id, lesion_id=g.lesion_id, image_path=g.path,
                                 days_since_first=g.day, label=g.label, diagnosis=g.diagnosis_3.fillna(g.diagnosis_1)))
        jobs.append((lid, rows.sort_values(["days_since_first"]).reset_index(drop=True), g.split.iloc[0]))
    total = img.lesion_id.nunique()
    already = total - len(jobs) - waiting
    log(f"{total:,} lesions; {already:,} already measured; {len(jobs):,} to measure; {waiting:,} skipped (images missing)")
    log(f"processes: {a.procs}; parts folder: {PARTS}; log file: {log.path}")

    st = dict(done=0, failed_lesions=0, failed_visits=0, split="")
    lock, stop, t0 = threading.Lock(), threading.Event(), time.time()

    def report():
        while not stop.wait(10):
            with lock:
                d, fl, fv, sp = st["done"], st["failed_lesions"], st["failed_visits"], st["split"]
            log(f"measurement: lesions {already + d:,} / {total:,} (this run {d:,} / {len(jobs):,}, now: {sp}) | "
                f"failures: {fl} lesions, {fv} visits | time left {eta(d, len(jobs), t0)}")

    th = threading.Thread(target=report, daemon=True)
    th.start()
    split_of = {j[0]: j[2] for j in jobs}
    with Pool(a.procs, initializer=_init, maxtasksperchild=200) as pool:
        for lid, fv in pool.imap_unordered(work, jobs, chunksize=1):
            with lock:
                st["done"] += 1
                st["split"] = split_of[lid]
                if fv < 0:
                    st["failed_lesions"] += 1
                else:
                    st["failed_visits"] += fv
    stop.set()
    th.join()
    log.header("MEASUREMENT SUMMARY")
    log(f"measured {st['done']:,} lesions in {(time.time() - t0) / 60:.1f} min; lesions that failed: {st['failed_lesions']}; "
        f"visits with an error: {st['failed_visits']}")
    have = {p.stem for p in PARTS.glob("*.pkl")}
    for split in ("test", "calibration", "train"):
        ids = set(img[img.split == split].lesion_id)
        log(f"  {split:11s}: {len(ids & have):,} / {len(ids):,} lesions measured")
    if waiting or len(have) < total:
        log("Some lesions are not measured yet. Run the same command again (after the download is complete).")
        sys.exit(1)


if __name__ == "__main__":
    main()
