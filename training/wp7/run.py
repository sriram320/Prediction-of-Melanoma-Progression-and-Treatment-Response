"""WP7: scores the UQ lesions once with the frozen v2, v3 and wp4b warning (PROTOCOL.md). Resumable; prints progress every 10 s.

    D:\\ml-venv\\Scripts\\python.exe -u training\\wp7\\run.py [--procs 8]

Photo work is saved per lesion in training/data/wp7/parts (git-ignored). Scores are written once, when every lesion is measured.
"""
import argparse
import pickle
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2  # noqa: E402  (sets one thread per process before numpy loads)
import pandas as pd  # noqa: E402

REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "training" / "v3"))
import measure  # noqa: E402
from common import Log, eta  # noqa: E402

WORK = REPO / "training" / "data" / "wp7"
PARTS = WORK / "parts"
STEP = 365.25 / 2  # days between planned visits; real dates are not released


def init():
    """One copy of the image models per process; v3's 8-view safety check reuses v2's 8-view analysis of the same photo."""
    v2.init()
    from real_followup import extract
    extract._V, measure._X = v2.er._MODEL.vision, extract


def safety(path):
    """measure.safety_8view, with the analysis taken from the adapter's cache (check.py: identical to the stored values)."""
    a = v2.er._MODEL._analyse(v2.er.load_image(path))
    return dict(sharpness8=float(a.sharpness), glare8=float(a.glare), ood8=float(measure._X._V.ood_distance(a.embedding)),
                mask_area8=int(a.mask.sum()), mask_conf8=None if a.mask_confidence is None else float(a.mask_confidence))


def work(j):
    lid, pid, visits, paths = j
    days = [(v - visits[0]) * STEP for v in visits]
    out = {}
    try:
        out["v2"] = v2.score(lid, pid, days, paths)
    except Exception as e:  # noqa: BLE001
        out["v2"] = dict(lesion_id=lid, patient_id=pid, risk=None, category="", reasons="analysis_failed", outcome="no category", error=repr(e))
    rows = pd.DataFrame(dict(participant_id=pid, lesion_id=lid, image_path=paths, days_since_first=[round(d) for d in days], label=0, diagnosis=""))
    try:
        rec = measure._X.lesion((lid, rows))
        for v, p in zip(rec["visits"], paths):
            try:
                v.update(safety(p))
            except Exception as e:  # noqa: BLE001
                v["safety_error"] = repr(e)
    except Exception as e:  # noqa: BLE001
        rec = dict(lesion_id=lid, participant_id=pid, error=repr(e), visits=[])
    out["rec"] = rec
    tmp = PARTS / f"{lid}.tmp"
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(PARTS / f"{lid}.pkl")
    return "error" in out["v2"] or "error" in rec or any("error" in v or "safety_error" in v for v in rec["visits"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if (WORK / "scores.csv").exists():
        sys.exit("STOPPED: these lesions have been scored. There is no second run.")
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "training/wp7", "training/v3", "training/wp4b", "ml_service", "vyshnavi"], capture_output=True, text=True, check=True).stdout.strip()
    assert not dirty, "commit the protocol and the scripts first:\n" + dirty
    PARTS.mkdir(parents=True, exist_ok=True)
    log = Log("wp7_uq")
    log.header("WP7: UQ FALSE-ALARM TEST (frozen v2, v3 and wp4b warning)")
    jobs = [(i, g.patient.iloc[0], g.visit.tolist(), g.path.tolist()) for i, g in pd.read_csv(WORK / "photos.csv").sort_values(["lesion", "visit"]).groupby("lesion")]
    todo = [j for j in jobs if not (PARTS / f"{j[0]}.pkl").exists()]
    photos = sum(len(j[3]) for j in todo)
    log(f"{len(jobs):,} lesions, {len(jobs) - len(todo):,} already done, {len(todo):,} to do ({photos:,} photos), {a.procs} processes; log {log.path}")
    st, stop, t0 = dict(n=0, photos=0, bad=0), threading.Event(), time.time()

    def report():
        while not stop.wait(10):
            log(f"lesions {len(jobs) - len(todo) + st['n']:,} / {len(jobs):,} | lesions with an error {st['bad']} | time left {eta(st['n'], len(todo), t0)}")

    threading.Thread(target=report, daemon=True).start()
    with Pool(a.procs, initializer=init, maxtasksperchild=100) as pool:
        for bad in pool.imap_unordered(work, todo, chunksize=1):
            st["n"] += 1
            st["bad"] += int(bad)
    stop.set()
    from models import v3, wp4b
    parts = [pickle.loads((PARTS / f"{j[0]}.pkl").read_bytes()) for j in jobs]
    keep = ["lesion_id", "risk", "outcome", "reasons"]
    t = pd.DataFrame([dict(lesion_id=j[0], patient_id=j[1], visits=len(j[2])) for j in jobs])
    t = t.merge(pd.DataFrame([p["v2"] for p in parts])[keep].add_prefix("v2_"), left_on="lesion_id", right_on="v2_lesion_id")
    t = t.merge(v3([p["rec"] for p in parts])[keep].add_prefix("v3_"), left_on="lesion_id", right_on="v3_lesion_id")
    t = t.merge(wp4b([p["rec"] for p in parts])[["lesion_id", "judged", "warned"]].add_prefix("wp4b_"), left_on="lesion_id", right_on="wp4b_lesion_id")
    assert len(t) == len(jobs)
    t.drop(columns=["v2_lesion_id", "v3_lesion_id", "wp4b_lesion_id"]).to_csv(WORK / "scores.csv", index=False)
    log.header("ALL LESIONS SCORED")


if __name__ == "__main__":
    main()
