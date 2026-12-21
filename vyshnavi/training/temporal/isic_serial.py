"""Real serial dermoscopy from the public ISIC archive -> manifest for evaluate_real.py.

The ISIC archive snapshot (isic-archive.s3.amazonaws.com/snapshots/ISIC_metadata.parquet) has `lesion_id` and
`acquisition_day` (days since the patient's first image). Lesions imaged on two or more days are real follow-up,
mostly from the University of Queensland, plus ViDIR (Vienna), the MEL-SELF trial and MSK. Licences: CC-BY, CC-BY-NC
or CC-0, as given per image in the metadata (research use; keep the attribution).

Leakage guard: a lesion is dropped if ANY of its images is in a set the image models or the sequence model trained or
were selected on (ISIC 2017 splits, ISIC 2019 training, ISIC 2020 training). The 2019/2020 ground-truth CSVs are
downloaded from the same bucket.

Label: 1 = melanoma (in situ, invasive or NOS) in diagnosis_3; 0 = diagnosis_1 'Benign'; else unknown (not scored).

  python vyshnavi/training/temporal/isic_serial.py --work /data/isic_serial --benign 600
  python vyshnavi/training/temporal/evaluate_real.py --manifest /data/isic_serial/manifest.csv --model <model dir> --prefixes
"""
import argparse
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BUCKET = "https://isic-archive.s3.amazonaws.com"
REPO = Path(__file__).resolve().parents[3]
SEEN = {"isic2019": "challenges/2019/ISIC_2019_Training_GroundTruth.csv",
        "isic2020": "challenges/2020/ISIC_2020_Training_GroundTruth_v2.csv"}


def fetch(key: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BUCKET}/{key}", timeout=120) as r:
            data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest


def seen_images(work: Path) -> set:
    ids = set(pd.read_csv(REPO / "training" / "melanotrack_ml" / "splits" / "isic2017_splits.csv").image_id)
    for name, key in SEEN.items():
        df = pd.read_csv(fetch(key, work / "meta" / Path(key).name))
        ids |= set(df.iloc[:, 0])  # first column: image id (image / image_name)
    return ids


def build(work: Path, n_benign: int, seed: int = 0) -> pd.DataFrame:
    meta = pd.read_parquet(fetch("snapshots/ISIC_metadata.parquet", work / "meta" / "ISIC_metadata.parquet"))
    d = meta[meta.lesion_id.notna() & meta.acquisition_day.notna() & (meta.image_type == "dermoscopic")]
    days = d.groupby("lesion_id").acquisition_day.nunique()
    d = d[d.lesion_id.isin(days[days >= 2].index)]
    seen = seen_images(work)
    leaked = set(d[d.isic_id.isin(seen)].lesion_id)
    d = d[~d.lesion_id.isin(leaked)].copy()
    dx3 = d.diagnosis_3.fillna("").str.lower()
    d["label"] = pd.NA
    d.loc[dx3.str.contains("melanoma") & ~dx3.str.contains("atypical"), "label"] = 1
    d.loc[d.diagnosis_1.eq("Benign"), "label"] = 0
    lesion_label = d.groupby("lesion_id").label.max()  # a lesion is malignant if any of its images says so
    d["label"] = d.lesion_id.map(lesion_label)
    mal = lesion_label[lesion_label == 1].index
    ben = lesion_label[lesion_label == 0].sample(frac=1, random_state=seed).index[:n_benign]
    d = d[d.lesion_id.isin(set(mal) | set(ben))]
    print(f"serial lesions after leakage guard: {d.lesion_id.nunique()} ({len(mal)} melanoma, {len(ben)} benign sampled); "
          f"dropped {len(leaked)} lesions with an image the models saw")
    img_dir = work / "images"
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: fetch(f"images/{i}.jpg", img_dir / f"{i}.jpg"), d.isic_id))
    return pd.DataFrame(dict(
        participant_id=d.patient_id.fillna(d.lesion_id), lesion_id=d.lesion_id, image_path=[str(img_dir / f"{i}.jpg") for i in d.isic_id],
        days_since_first=d.acquisition_day.astype(int), modality="dermoscopic", label=d.label,
        diagnosis=d.diagnosis_3.fillna(d.diagnosis_1), isic_id=d.isic_id, attribution=d.attribution, licence=d.copyright_license))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=REPO / "training" / "data" / "isic_serial")
    ap.add_argument("--benign", type=int, default=600, help="benign serial lesions to sample (all melanomas are kept)")
    a = ap.parse_args()
    m = build(a.work, a.benign)
    m.to_csv(a.work / "manifest.csv", index=False)
    print(f"{len(m)} images, {m.lesion_id.nunique()} lesions, {m.participant_id.nunique()} patients -> {a.work / 'manifest.csv'}")
