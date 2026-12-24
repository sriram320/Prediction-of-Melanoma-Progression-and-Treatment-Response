"""Which lesions are tested, and which photos are extracted (PROTOCOL.md, "Lesions"). Reads names, tables and thumbnails only; scores nothing.

    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\pick.py            # counts, writes training/data/wp7/photos.csv (git-ignored)
    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\pick.py extract    # writes only those photos to D:\\datasets\\uq_wp7
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1] / "data" / "wp7"
ZIP = Path(r"D:\DATASET DOWNLOAD\866990d01449152d_NIMARE-A11453_A11453.zip")
PHOTOS = Path(r"D:\datasets\uq_wp7")
SAME = 0.5         # mean colour difference (0-255) of 24 x 16 thumbnails: the same photo saved again
CANCER = {"melanoma", "basal cell carcinoma", "squamous cell carcinoma"}
KEEP_FREE = 10e9


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest mean colour difference of each thumbnail in `a` to any in `b`."""
    b = b.reshape(len(b), -1).astype(np.float32)
    return np.array([np.abs(b - t.reshape(-1).astype(np.float32)).mean(1).min() for t in a])


def choose():
    m, t = pd.read_pickle(WORK / "match.pkl"), pd.read_pickle(WORK / "derm.pkl")
    x = m.file.str.extract(r"^((?:General|HighRisk)\d+)_(Lesion\d+)_visit(\d+)(.*)\.jpg$")
    m = m.assign(patient=x[0], lesion=x[0] + "_" + x[1], visit=pd.to_numeric(x[2]), extra=x[3])
    steps = []
    count = lambda name, d: steps.append(dict(step=name, lesions=int(d.lesion.nunique()), patients=int(d.patient.nunique())))  # noqa: E731
    named = m.dropna(subset=["lesion"])
    count("dermoscopy lesions in the archive with a readable name", named)
    d = named[~named.patient.isin(set(m[m["diff"] <= SAME].patient.dropna()))]
    count("patient has no photo in our serial data", d)
    A, I = np.load(WORK / "thumb_archive.npz"), np.load(WORK / "thumb_isic.npz")
    at = {n: k for k, n in enumerate(A["names"])}
    near = nearest(A["thumbs"][[at[n] for n in d.full]], I["thumbs"])
    print("closest ISIC photo we never downloaded, colour difference:", np.histogram(near, [0, .25, .5, 1, 1.5, 2, 3, 5, 255])[0].tolist(), "for 0-.25-.5-1-1.5-2-3-5+")
    hit = d[near <= SAME]
    print(f"photos that match one of those {len(I['names']):,}: {len(hit)}, in {hit.lesion.nunique()} lesions of {hit.patient.nunique()} patients")
    count("the lesion has no photo among the never-downloaded ISIC photos", d[~d.lesion.isin(set(hit.lesion))])
    d = d[~d.patient.isin(set(hit.patient))]
    count("nor has any other lesion of the patient (whole patient dropped)", d)
    d = d[d.visit.between(1, 7)].sort_values(["lesion", "visit", "extra"]).drop_duplicates(["lesion", "visit"])
    d = d[d.groupby("lesion").visit.transform("size") >= 2]
    count("two or more visits", d)
    dx = t[t.lesion.isin(d.lesion)].groupby("lesion").Diagnosis.agg(lambda s: ";".join(sorted(set(s))))
    d = d.assign(diagnosis=d.lesion.map(dx))
    names = d.drop_duplicates("lesion").diagnosis.fillna("no table row").value_counts()
    print("diagnoses at this point:", names.to_dict())
    good = d.diagnosis.notna() & ~d.diagnosis.fillna("").map(lambda s: any(p in CANCER or p.lower().startswith("other") for p in s.split(";")))
    d = d[good]
    count("not diagnosed as cancer, diagnosis known and clear", d)
    d = d.assign(path=[str(PHOTOS / n) for n in d.file])
    size = {i.filename: i.file_size for i in zipfile.ZipFile(ZIP).infolist()}
    d["bytes"] = d.full.map(size)
    d[["lesion", "patient", "visit", "file", "full", "path", "bytes", "diagnosis"]].to_csv(WORK / "photos.csv", index=False)
    n = d.groupby("lesion").size()
    out = dict(steps=steps, photos=len(d), gigabytes=round(d.bytes.sum() / 1e9, 2), visits_per_lesion={int(k): int(v) for k, v in n.value_counts().sort_index().items()},
               lesions_by_group=d.drop_duplicates("lesion").patient.str.extract(r"^(\D+)")[0].value_counts().to_dict(), diagnoses=d.drop_duplicates("lesion").diagnosis.value_counts().to_dict())
    print(json.dumps(out, indent=1))
    return out


def extract():
    d = pd.read_csv(WORK / "photos.csv")
    free = shutil.disk_usage("D:\\").free
    todo = d[[not (Path(p).exists() and Path(p).stat().st_size == b) for p, b in zip(d.path, d.bytes)]]
    assert free - todo.bytes.sum() > KEEP_FREE, "this would leave less than 10 GB free"
    PHOTOS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for full, path in zip(todo.full, todo.path):
            tmp = Path(path + ".tmp")
            tmp.write_bytes(z.read(full))   # zipfile checks the CRC
            tmp.replace(path)
    print(f"{len(d)} photos in {PHOTOS} ({len(todo)} new); free on D: {shutil.disk_usage('D:' + chr(92)).free / 1e9:.1f} GB")


if __name__ == "__main__":
    extract() if sys.argv[1:] == ["extract"] else choose()
