"""Real serial images as lesion sequences: one manifest format for any dataset, plus a converter for the UQ dataset.

Manifest (CSV, one row per image):
  participant_id   person; every split keeps one person's lesions together
  lesion_id        the same lesion across visits
  image_path       absolute, or relative to --root
  visit_date       YYYY-MM-DD (or give days_since_first instead)
  modality         dermoscopic | clinical_photo | 3d_tbp
  label            1 = lesion later excised and malignant (melanoma; optionally BCC/SCC), 0 = benign follow-up,
                   empty = unknown (scored but left out of the metrics)
  diagnosis        free text, for the tables only
  excision_date    optional: date of the excision, for the lead-time analysis

UQ dataset (Sci Data 2025, doi:10.1038/s41597-025-05880-2; data doi:10.48610/A13DEAF). Its metadata column names were
NOT checked here (the files need the UQ data reuse agreement). `UQ_COLUMNS` is a guess to correct after download;
`uq_to_manifest` stops with the list of the real columns when a guessed one is missing.
"""
import argparse
from pathlib import Path

import pandas as pd

MANIFEST_COLUMNS = ["participant_id", "lesion_id", "image_path", "visit_date", "modality", "label", "diagnosis"]

# guessed UQ metadata names -> manifest names (CORRECT THESE once the files are downloaded)
UQ_COLUMNS = {
    "participant_id": "participant_id",
    "lesion_id": "lesion_id",
    "image_path": "image_path",
    "visit_date": "visit_date",
    "modality": "image_type",
    "diagnosis": "diagnosis",
}
UQ_MODALITY = {"dermoscopic": "dermoscopic", "dermoscopy": "dermoscopic", "tile": "3d_tbp", "tbp": "3d_tbp"}
MALIGNANT = ("melanoma",)  # add "basal cell carcinoma", "squamous cell carcinoma" for any skin cancer


def uq_to_manifest(meta_csv: Path, columns: dict = UQ_COLUMNS, malignant=MALIGNANT) -> pd.DataFrame:
    meta = pd.read_csv(meta_csv)
    missing = [v for v in columns.values() if v not in meta.columns]
    if missing:
        raise SystemExit(f"Columns {missing} not in {meta_csv}. Its columns are: {list(meta.columns)}. "
                         "Edit UQ_COLUMNS in vyshnavi/training/temporal/real_sequences.py.")
    df = meta.rename(columns={v: k for k, v in columns.items()})[list(columns)]
    df["modality"] = df.modality.astype(str).str.lower().map(lambda m: next((v for k, v in UQ_MODALITY.items() if k in m), m))
    dx = df.diagnosis.fillna("").astype(str).str.lower()
    # UQ: lesions without histopathology were not flagged by clinicians and count as benign (dataset description)
    df["label"] = dx.map(lambda d: 1 if any(m in d for m in malignant) else 0)
    return df


def load_manifest(path: Path, root: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = [c for c in ("participant_id", "lesion_id", "image_path", "modality") if c not in df.columns]
    if need or not ({"visit_date", "days_since_first"} & set(df.columns)):
        raise SystemExit(f"{path}: missing columns {need or ['visit_date or days_since_first']}")
    if "visit_date" in df.columns:
        df["visit_date"] = pd.to_datetime(df.visit_date).dt.date
    else:
        df["visit_date"] = (pd.Timestamp("2000-01-01") + pd.to_timedelta(df.days_since_first, unit="D")).dt.date
    if root is not None:
        df["image_path"] = [str(p if Path(p).is_absolute() else Path(root) / p) for p in df.image_path]
    if "label" not in df.columns:
        df["label"] = pd.NA
    return df.sort_values(["lesion_id", "visit_date"]).reset_index(drop=True)


def sequences(df: pd.DataFrame, min_visits: int = 2):
    """Yields (lesion_id, rows) with at least `min_visits` visit dates that have a dermoscopic image."""
    for lid, g in df.groupby("lesion_id", sort=False):
        if g[g.modality == "dermoscopic"].visit_date.nunique() >= min_visits:
            yield lid, g


def summary(df: pd.DataFrame) -> dict:
    seq = dict(sequences(df))
    lab = df.drop_duplicates("lesion_id").set_index("lesion_id").label
    return dict(images=len(df), lesions=int(df.lesion_id.nunique()), participants=int(df.participant_id.nunique()),
                serial_lesions=len(seq), serial_malignant=int(sum(lab.get(k) == 1 for k in seq)),
                serial_benign=int(sum(lab.get(k) == 0 for k in seq)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert UQ metadata to a manifest, or summarise a manifest.")
    ap.add_argument("--uq-metadata", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    a = ap.parse_args()
    if a.uq_metadata:
        uq_to_manifest(a.uq_metadata).to_csv(a.manifest, index=False)
    print(summary(load_manifest(a.manifest)))
