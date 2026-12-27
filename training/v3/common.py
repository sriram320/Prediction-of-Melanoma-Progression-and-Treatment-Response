"""Shared definitions for model v3 (training/v3/PROTOCOL.md): data tables, the patient split, logging and progress.

Run every v3 script from the repository root with D:\\ml-venv\\Scripts\\python.exe (pandas, pyarrow 18.1.0,
scikit-learn 1.5.2, onnxruntime, OpenCV).
"""
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
META = REPO / "training" / "data" / "isic_serial" / "meta"
WORK = REPO / "training" / "data" / "v3"
IMAGES = REPO / "training" / "data" / "isic_serial" / "images"   # same folder as Vyshnavi's isic_serial.py
LOGS = REPO / "training" / "data" / "logs"
SPLIT_FILE = REPO / "training" / "v3" / "split.csv"
HER_TEST = REPO / "vyshnavi" / "results" / "real_followup_isic_2026-12-20" / "lesions.csv"
BUCKET = "https://isic-archive.s3.amazonaws.com"
META_SHA256 = "faee5ce229c9923914b0ea5ffb7c069eae3d2e19730849f42abd1a2a68d99134"


def md5int(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def serial_images() -> pd.DataFrame:
    """Dermoscopic images of lesions imaged on 2+ days, with Vyshnavi's labels (PROTOCOL section 0)."""
    m = pd.read_parquet(META / "ISIC_metadata.parquet")
    d = m[m.lesion_id.notna() & m.acquisition_day.notna() & (m.image_type == "dermoscopic")]
    days = d.groupby("lesion_id").acquisition_day.nunique()
    d = d[d.lesion_id.isin(days[days >= 2].index)].copy()
    dx3 = d.diagnosis_3.fillna("").str.lower()
    d["lab"] = np.nan
    d.loc[d.diagnosis_1.eq("Benign"), "lab"] = 0
    d.loc[dx3.str.contains("melanoma") & ~dx3.str.contains("atypical"), "lab"] = 1
    d["label"] = d.lesion_id.map(d.groupby("lesion_id").lab.max())
    d["patient_id"] = d.patient_id.fillna(d.lesion_id)
    d["day"] = d.acquisition_day.astype(int)
    return d.drop(columns="lab")


def split_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per lesion: pool (A/B/C), split (train/calibration/test), label (PROTOCOL sections b and a)."""
    g20 = pd.read_csv(META / "ISIC_2020_Training_GroundTruth_v2.csv")
    pat20 = dict(zip(g20.image_name, g20.patient_id))
    trained = pd.Series([i in pat20 and md5int("20:" + pat20[i]) % 10 >= 2 for i in d.isic_id], index=d.index)
    L = d.assign(trained=trained).groupby("lesion_id").agg(
        patient_id=("patient_id", "first"), label=("label", "first"), trained=("trained", "any"),
        images=("isic_id", "size"), visits=("day", "nunique"))
    her = set(pd.read_csv(HER_TEST).lesion_id)
    L["her_test"] = L.index.isin(her)
    test_patients = set(L[L.her_test].patient_id)
    pat_trained = L.groupby("patient_id").trained.any()
    L["pool"] = np.where(L.patient_id.isin(test_patients), "A", np.where(L.patient_id.map(pat_trained), "C", "B"))
    # pool A: by stratum (patient has a melanoma or not), sorted by md5("v3-split:" + patient), every 3rd -> calibration
    A = L[L.pool == "A"].groupby("patient_id").label.max().rename("mel").to_frame()
    A["h"] = [md5int("v3-split:" + p) for p in A.index]
    A = A.sort_values(["mel", "h"])
    A["cal"] = A.groupby("mel").cumcount() % 3 == 0
    L["split"] = np.select([L.pool == "C", L.pool == "B", L.patient_id.map(A.cal).eq(True)],
                           ["train", "calibration", "calibration"], "test")
    L["label"] = L.label.astype(int)
    return L.drop(columns="trained").reset_index()


class Log:
    """Prints to the console and appends the same line to training/data/logs/<name>_<time>.log."""

    def __init__(self, name: str):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.path = LOGS / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.f = open(self.path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        stamp = f"[{datetime.now():%H:%M:%S}] "
        print(stamp + line, flush=True)
        self.f.write(stamp + line + "\n")
        self.f.flush()

    def header(self, title: str):
        self("=" * 78)
        self(title)
        self("=" * 78)


def eta(done: float, total: float, started: float) -> str:
    if done <= 0:
        return "unknown"
    left = (time.time() - started) / done * max(total - done, 0)
    h, r = divmod(int(left), 3600)
    return f"{h}h {r // 60:02d}m" if h else f"{r // 60}m {r % 60:02d}s"


def check_python():
    if sys.version_info < (3, 10):
        raise SystemExit("Use D:\\ml-venv\\Scripts\\python.exe")
