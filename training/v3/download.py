"""Downloads every serial image in training/data/v3/images.csv from the public ISIC bucket. Resumable.

  D:\\ml-venv\\Scripts\\python.exe -u training/v3/download.py [--threads 16]

A file counts as done when it exists and ends with the JPEG end marker. Each file is written to a .tmp name and
renamed when complete, so an interrupted run never leaves a half file under the real name. Running the same command
again skips every finished file. Prints a progress line every 10 s; the same lines go to training/data/logs/.
"""
import argparse
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUCKET, WORK, Log, eta  # noqa: E402


def complete(p: Path) -> bool:
    try:
        if p.stat().st_size < 1000:
            return False
        with open(p, "rb") as f:
            f.seek(-2, 2)
            return f.read(2) == b"\xff\xd9"
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    log = Log("download")
    log.header("STEP 1 of 2: DOWNLOAD the serial ISIC images (resumable)")
    rows = pd.read_csv(WORK / "images.csv")
    paths = [Path(p) for p in rows.path]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    have = [p for p in paths if complete(p)]
    todo = [p for p in paths if not complete(p)]
    total = len(paths)
    have_bytes = sum(p.stat().st_size for p in have)
    log(f"{total} images in the manifest; {len(have)} already complete ({have_bytes / 1e9:.2f} GB); {len(todo)} to fetch")
    log(f"log file: {log.path}")

    lock = threading.Lock()
    st = dict(done=0, bytes=0, failed=[])
    t0 = time.time()

    def fetch(p: Path):
        url = f"{BUCKET}/images/{p.name}"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                if not data.endswith(b"\xff\xd9"):
                    raise IOError("incomplete JPEG")
                tmp = p.with_suffix(".jpg.tmp")
                tmp.write_bytes(data)
                tmp.replace(p)
                with lock:
                    st["done"] += 1
                    st["bytes"] += len(data)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    with lock:
                        st["failed"].append((p.name, repr(e)[:120]))
                else:
                    time.sleep(2 * (attempt + 1))

    stop = threading.Event()

    def report():
        while not stop.wait(10):
            with lock:
                done, b, nf = st["done"], st["bytes"], len(st["failed"])
            el = max(time.time() - t0, 1e-6)
            avg = (have_bytes + b) / max(len(have) + done, 1)
            log(f"download: files {len(have) + done:,} / {total:,} | GB {(have_bytes + b) / 1e9:.2f} / ~{avg * total / 1e9:.1f} (est.) "
                f"| {b / el / 1e6:.1f} MB/s | failed {nf} | time left {eta(done, len(todo), t0)}")

    th = threading.Thread(target=report, daemon=True)
    th.start()
    with ThreadPoolExecutor(a.threads) as pool:
        list(pool.map(fetch, todo))
    stop.set()
    th.join()
    el = time.time() - t0
    log.header("DOWNLOAD SUMMARY")
    log(f"fetched {st['done']:,} files, {st['bytes'] / 1e9:.2f} GB in {el / 60:.1f} min "
        f"({st['bytes'] / max(el, 1e-6) / 1e6:.1f} MB/s)")
    ok = sum(complete(p) for p in paths)
    log(f"complete on disk: {ok:,} / {total:,}; failed this run: {len(st['failed'])}")
    for name, err in st["failed"][:20]:
        log(f"  failed: {name} {err}")
    if ok < total:
        log("Not every image is present. Run the same command again to retry the missing ones.")
        sys.exit(1)


if __name__ == "__main__":
    main()
