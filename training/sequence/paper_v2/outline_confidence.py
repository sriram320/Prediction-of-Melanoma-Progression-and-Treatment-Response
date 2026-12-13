"""Paper v2, item 3a. The website's outline confidence for every simulated visit of visits.npz.

Each visit is simulated again with the seeds of build_sequences.py (the pictures are identical) and outlined with the
website's 8 views. Only two new values are stored per visit: the confidence (agreement of the 8 outlines) and the size
of the 8-view outline. Nothing in visits.npz changes. Results are saved in small parts, so a stopped run resumes.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/outline_confidence.py --split cal val train
  D:/ml-venv/Scripts/python training/sequence/paper_v2/outline_confidence.py --split test   # only after the freeze

Output: training/data/paper_v2/confidence/<split>_<k>.json (git-ignored)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import build_sequences as B  # noqa: E402
from common import IMG, REPO, WORK  # noqa: E402

OUT = REPO / "training" / "data" / "paper_v2" / "confidence"
FROZEN = "training/sequence/paper_v2/frozen.json"
CHUNK = 14


def run(row):
    from app.longitudinal.vision import to_frame
    img = np.asarray(Image.open(IMG / f"{row['image_id']}.jpg").convert("RGB"))
    mask, out = B.source_mask(row, img), []
    for version in ("prog", "calm"):
        rng = np.random.default_rng(zlib.crc32(f"{row['image_id']}|{version}|s3".encode()))  # as build_sequences.run
        for v in B.simulate(img, mask, B.sequence_params(rng, version, row["melanoma"]), rng):
            m, conf = B._vision.segment(v["img"], to_frame(v["img"])[1], views=8)
            out.append(dict(image_id=row["image_id"], version=version, t=int(v["t"]), month=float(v["month"]),
                            confidence=float(conf), outline_px=int(m.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", required=True, choices=["train", "val", "cal", "test"])
    ap.add_argument("--procs", type=int, default=7)
    args = ap.parse_args()
    if "test" in args.split and not subprocess.run(["git", "ls-files", FROZEN], cwd=REPO, capture_output=True, text=True).stdout:
        raise SystemExit("STOPPED: the test lesions stay closed until frozen.json is committed.")
    used = set(np.load(WORK / "visits.npz")["image_id"])
    index = pd.read_csv(WORK / "index.csv")
    index = index[index.image_id.isin(used)]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(args.procs, initializer=B._init) as pool:
        for split in args.split:
            rows = index[index.split == split].to_dict("records")
            for k in range(0, len(rows), CHUNK):
                part = OUT / f"{split}_{k:05d}.json"
                if part.exists():
                    continue
                res = [r for lesion in pool.imap_unordered(run, rows[k:k + CHUNK]) for r in lesion]
                part.with_suffix(".tmp").write_text(json.dumps(res), encoding="utf-8")
                part.with_suffix(".tmp").replace(part)
                print(f"{split} {min(k + CHUNK, len(rows))}/{len(rows)} lesions, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
