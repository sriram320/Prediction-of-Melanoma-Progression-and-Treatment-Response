"""Step 3a. Downloads the public ISIC images used for the sequence model (about 2,400, not the full archives).

Lesions are chosen so that the step 2 classifier never saw them, otherwise its embeddings would look better on the
training sequences than on new patients:
  pool  ISIC 2019/2020 internal test images of notebook 02 (unseen lesions/patients): every melanoma + a sample of
        benign lesions, one image per lesion; plus the ISIC 2017 validation split (used there only to pick the
        epoch and the temperature). Split by lesion/patient into train / val / cal.
  test  the same 430 ISIC 2017 test images as Weeks 5-9, with their expert outlines.

Output: WORK/index.csv, WORK/images/*.jpg (300 x 300), WORK/masks/*.png (expert outlines, ISIC 2017 only)
"""
import hashlib
import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from common import IMG, MASK, ML, MODEL_DIR, SEED, SIZE, WORK

ISIC = "https://isic-archive.s3.amazonaws.com/challenges"
BENIGN = {"isic2019": 700, "isic2020": 500}
THREADS = 24


class HttpFile(io.RawIOBase):
    """A remote file read with HTTP range requests (as in notebook 02)."""

    def __init__(self, url, size=None):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.size = size or int(self.s.head(url, timeout=60).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        b[:len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def table(path):
    dest = WORK / "raw" / path.split("/")[-1]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{ISIC}/{path}", timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return pd.read_csv(dest)


def build_index():
    seen = pd.read_csv(MODEL_DIR / "classifier_test_per_image.csv")  # exactly the images notebook 02 held out
    m19 = table("2019/ISIC_2019_Training_Metadata.csv")
    m20 = table("2020/ISIC_2020_Training_GroundTruth_v2.csv")
    group = {**dict(zip(m19.image, "19:" + m19.lesion_id.fillna(m19.image))),
             **dict(zip(m20.image_name, "20:" + m20.patient_id))}
    parts = []
    for src, n in BENIGN.items():
        s = seen[seen.source == src].copy()
        s["group"] = s.image_id.map(group)
        s = s.sample(frac=1, random_state=SEED)
        if src == "isic2019":
            s = s.drop_duplicates("group")  # several photos of one lesion: keep one
        mel = s[s.dx == "MEL"]
        parts.append(pd.concat([mel, s[s.dx != "MEL"].head(n)]))
    s17 = pd.read_csv(ML / "splits" / "isic2017_splits.csv")
    s17 = s17[s17.split != "train"].assign(source="isic2017", group="17:" + s17.group,
                                          dx=s17.dx.map({"melanoma": "MEL", "nevus": "NV", "seb_keratosis": "BKL"}))
    held = s17[s17.split == "test"].drop_duplicates("image_id")
    pool17 = s17[(s17.split == "val") & ~s17.group.isin(held.group)].drop_duplicates("group")
    pool = pd.concat([*parts, pool17], ignore_index=True)[["image_id", "source", "dx", "group"]]
    u = pool.group.map(lambda g: int(hashlib.md5(("step3" + g).encode()).hexdigest(), 16) % 100)
    pool["split"] = np.where(u < 55, "train", np.where(u < 75, "val", "cal"))
    index = pd.concat([pool, held.assign(split="test")[["image_id", "source", "dx", "group", "split"]]], ignore_index=True)
    index["melanoma"] = (index.dx == "MEL").astype(int)
    for name, part in index.groupby("split"):
        assert not set(part.group) & set(index.group[index.split != name]), f"a lesion/patient crosses {name}"
    return index


def save_image(stem, data):
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (SIZE * 2, SIZE * 2))  # the same resize as notebook 02
    arr = cv2.resize(np.asarray(img.convert("RGB")), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    Image.fromarray(arr).save(IMG / f"{stem}.jpg", quality=95)


def save_mask(stem, data):
    m = np.asarray(Image.open(io.BytesIO(data)).convert("L").resize((SIZE, SIZE), Image.BILINEAR))
    Image.fromarray(((m > 127) * 255).astype(np.uint8)).save(MASK / f"{stem}.png")


def pull(path, wanted, folder, suffix, save):
    """Extracts the wanted members of a remote zip with parallel range requests."""
    todo = {i for i in wanted if not (folder / f"{i}{suffix}").exists()}
    if not todo:
        return
    size = int(requests.head(f"{ISIC}/{path}", timeout=60).headers["Content-Length"])
    directory = zipfile.ZipFile(io.BufferedReader(HttpFile(f"{ISIC}/{path}", size), 1 << 20))
    members = []
    for info in directory.infolist():
        stem = info.filename.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("_segmentation", "")
        if stem in todo and not info.filename.startswith("__MACOSX") and info.filename.lower().endswith((".jpg", ".png")):
            members.append((stem, info))
    local = threading.local()

    def job(item):
        stem, info = item
        if not hasattr(local, "raw"):
            local.raw = HttpFile(f"{ISIC}/{path}", size)
        # one request for the local header + compressed bytes of this member
        local.raw.seek(info.header_offset)
        blob = io.BytesIO(local.raw.read(info.compress_size + 30 + len(info.filename.encode()) + 1024)).getvalue()
        start = 30 + int.from_bytes(blob[26:28], "little") + int.from_bytes(blob[28:30], "little")
        data = blob[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            import zlib
            data = zlib.decompress(data, -15)
        assert zipfile.crc32(data) == info.CRC, f"{stem}: corrupted download"
        save(stem, data)

    with ThreadPoolExecutor(THREADS) as pool:
        list(tqdm(pool.map(job, members), total=len(members), desc=path.split("/")[-1], mininterval=20))


if __name__ == "__main__":
    for p in (IMG, MASK):
        p.mkdir(parents=True, exist_ok=True)
    index = build_index()
    index.to_csv(WORK / "index.csv", index=False)
    print(index.groupby(["split", "source"]).melanoma.agg(["size", "sum"]).rename(columns={"size": "lesions", "sum": "melanomas"}))
    ids = {s: set(g.image_id) for s, g in index.groupby("source")}
    for part in ("Training", "Validation"):
        pull(f"2017/ISIC-2017_{part}_Part1_GroundTruth.zip", ids["isic2017"], MASK, ".png", save_mask)
    pull("2019/ISIC_2019_Training_Input.zip", ids["isic2019"], IMG, ".jpg", save_image)
    pull("2020/ISIC_2020_Training_JPEG.zip", ids["isic2020"], IMG, ".jpg", save_image)
    for part in ("Training", "Validation"):
        pull(f"2017/ISIC-2017_{part}_Data.zip", ids["isic2017"], IMG, ".jpg", save_image)
    missing = [i for i in index.image_id if not (IMG / f"{i}.jpg").exists()]
    print("images:", len(index) - len(missing), "of", len(index), "| missing:", missing[:10])
