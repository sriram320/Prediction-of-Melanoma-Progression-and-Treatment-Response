"""Runs the installed v2 model on the 1,883 v3 test lesions (PROTOCOL.md, section g). Resumable.

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/run_v2_test.py [--procs 6]

Uses Vyshnavi's vyshnavi/training/temporal/evaluate_real.py unchanged (imported: `_init`, `_score`): the ml-service
LongitudinalAdapter with every check on, every dermoscopic image of each lesion, JPEG draft decoding at 1,500 px, as
in her run of 20 Dec 2026 (without --prefixes: the full sequence only). Her 463 lesions in the v3 test set go first;
their results are compared with her stored ones by evaluate_test.py.

Each lesion is written to training/data/v3/v2_parts/<lesion_id>.pkl; running again skips finished lesions.
Progress every 10 s, also in training/data/logs/v2_test_<time>.log.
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
from common import HER_TEST, META, REPO, SPLIT_FILE, WORK, Log, eta  # noqa: E402

sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "temporal"))
import evaluate_real as er  # noqa: E402  (Vyshnavi's script, imported, not changed)

V2 = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v2"
PARTS = WORK / "v2_parts"
DRAFT = 1500


def job(j):
    lid, rows = j
    les, _ = er._score((lid, rows))
    (PARTS / f"{lid}.pkl").write_bytes(pickle.dumps(les))
    return lid, any("error" in r for r in les)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    log = Log("v2_test")
    log.header("v2 ON THE v3 TEST LESIONS (installed v2, every check on; Vyshnavi's evaluate_real.py, draft 1500)")
    PARTS.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLIT_FILE)
    test = sp[sp.split == "test"]
    img = pd.read_csv(WORK / "images.csv")
    img = img[img.lesion_id.isin(set(test.lesion_id))]
    man = pd.DataFrame(dict(participant_id=img.patient_id, lesion_id=img.lesion_id, image_path=img.path, modality="dermoscopic",
                            days_since_first=img.day, label=img.label.astype(int), diagnosis=img.diagnosis_3.fillna(img.diagnosis_1)))
    man["visit_date"] = (pd.Timestamp("2000-01-01") + pd.to_timedelta(man.days_since_first, unit="D")).dt.date
    # her manifest kept the metadata file's row order, and load_manifest's sort is stable (two keys): within a visit
    # the first image is the one the adapter uses, so keep that order to reproduce her results
    order = {i: k for k, i in enumerate(pd.read_parquet(META / "ISIC_metadata.parquet", columns=["isic_id"]).isic_id)}
    man["_o"] = img.isic_id.map(order).to_numpy()
    man = man.sort_values("_o").sort_values(["lesion_id", "visit_date"], kind="stable").drop(columns="_o").reset_index(drop=True)
    her = set(pd.read_csv(HER_TEST).lesion_id)
    jobs = [(lid, g) for lid, g in man.groupby("lesion_id", sort=True)]
    jobs.sort(key=lambda j: (j[0] not in her, j[0]))
    total = len(jobs)
    todo = [j for j in jobs if not (PARTS / f"{j[0]}.pkl").exists()]
    log(f"{total:,} test lesions ({sum(j[0] in her for j in jobs)} of them Vyshnavi's), {len(man):,} images; "
        f"{total - len(todo):,} already done; {len(todo):,} to run; {a.procs} processes")
    st = dict(done=0, err=0)
    lock, stop, t0 = threading.Lock(), threading.Event(), time.time()

    def report():
        while not stop.wait(10):
            with lock:
                d, e = st["done"], st["err"]
            log(f"v2: lesions {total - len(todo) + d:,} / {total:,} | errors {e} | time left {eta(d, len(todo), t0)}")

    threading.Thread(target=report, daemon=True).start()
    with Pool(a.procs, initializer=er._init, initargs=(str(V2), False, DRAFT, 1), maxtasksperchild=100) as pool:
        for lid, bad in pool.imap_unordered(job, todo, chunksize=1):
            with lock:
                st["done"] += 1
                st["err"] += int(bad)
    stop.set()
    rows = [r for j in jobs if (PARTS / f"{j[0]}.pkl").exists() for r in pickle.loads((PARTS / f"{j[0]}.pkl").read_bytes())]
    out = pd.DataFrame(rows)
    out.to_csv(WORK / "test_scores_v2.csv", index=False)
    log.header("v2 SUMMARY")
    log(f"ran {st['done']:,} lesions in {(time.time() - t0) / 60:.1f} min; lesions with an error: {st['err']}; "
        f"written {WORK / 'test_scores_v2.csv'} ({out.lesion_id.nunique():,} of {total:,} lesions)")
    if out.lesion_id.nunique() < total:
        log("Some lesions are missing. Run the same command again to resume.")
        sys.exit(1)


if __name__ == "__main__":
    main()
