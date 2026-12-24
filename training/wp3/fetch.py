"""Resumable HTTPS download with a free-disk guard and progress lines (standard library only)."""
import shutil
import time
import urllib.request
from pathlib import Path

MIN_FREE = 10 * 1024 ** 3  # keep at least 10 GB free on the disk


class DiskGuard(RuntimeError):
    pass


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def check_space(path: Path, need: int):
    free = shutil.disk_usage(path.anchor or path).free
    if free - need < MIN_FREE:
        raise DiskGuard(f"needs {need / 1e9:.2f} GB but only {free / 1e9:.1f} GB is free; 10 GB must stay free")


def fetch(url: str, dest: Path, log=print, every: float = 10.0) -> int:
    """Downloads url to dest, resuming a partial file; returns the size. Skips a file that is already complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        log(f"download: {dest.name} already complete ({size / 1e9:.2f} GB)")
        return size
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    check_space(dest, size - have)
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:   # the server ignored the range: start again
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    t0, last, start = time.time(), time.time(), have
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last >= every:
                            rate = (have - start) / max(time.time() - t0, 1e-6)
                            left = (size - have) / max(rate, 1)
                            log(f"download: {dest.name} {have / 1e9:.2f} / {size / 1e9:.2f} GB | {rate / 1e6:.1f} MB/s | "
                                f"time left {int(left // 60)}m {int(left % 60):02d}s")
                            last = time.time()
            break
        except Exception as e:  # noqa: BLE001 - retry, then give up
            log(f"download: {dest.name} attempt {attempt + 1} failed ({e!r}); retrying")
            time.sleep(min(60, 5 * 2 ** attempt))
            have = part.stat().st_size if part.exists() else 0
    if have != size:
        raise RuntimeError(f"{dest.name}: got {have} of {size} bytes")
    part.replace(dest)
    log(f"download: {dest.name} complete ({size / 1e9:.2f} GB)")
    return size
