"""Writes the v3 split (committed) and the image manifest (git-ignored), from the checksummed ISIC metadata.

  D:\\ml-venv\\Scripts\\python.exe training/v3/manifest.py

Outputs
  training/v3/split.csv            one row per serial lesion: patient, label, pool, split, Vyshnavi's test flag
  training/data/v3/images.csv      every serial image: lesion, day, licence, attribution, file path, used_by_v3
                                   (one image per lesion and day: the smallest ISIC id)
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, META, META_SHA256, SPLIT_FILE, WORK, serial_images, split_table  # noqa: E402


def main():
    sha = hashlib.sha256((META / "ISIC_metadata.parquet").read_bytes()).hexdigest()
    if sha != META_SHA256:
        raise SystemExit(f"ISIC_metadata.parquet has SHA-256 {sha}, not the protocol's {META_SHA256}")
    d = serial_images()
    L = split_table(d)
    L.sort_values(["split", "pool", "patient_id", "lesion_id"]).to_csv(SPLIT_FILE, index=False, lineterminator="\n")
    d = d.sort_values(["lesion_id", "day", "isic_id"])
    d["used_by_v3"] = ~d.duplicated(["lesion_id", "day"])
    d["split"] = d.lesion_id.map(L.set_index("lesion_id").split)
    WORK.mkdir(parents=True, exist_ok=True)
    out = d[["isic_id", "lesion_id", "patient_id", "day", "label", "split", "used_by_v3", "diagnosis_3", "diagnosis_1",
             "attribution", "copyright_license"]].rename(columns={"copyright_license": "licence"})
    out = out.assign(path=[str(IMAGES / f"{i}.jpg") for i in out.isic_id])
    out.to_csv(WORK / "images.csv", index=False)
    summary = L.groupby("split").agg(patients=("patient_id", "nunique"), lesions=("lesion_id", "size"),
                                     melanomas=("label", "sum"), her_test=("her_test", "sum"))
    print(summary.to_string())
    print(f"images: {len(out)} (used by v3 features: {int(out.used_by_v3.sum())}) -> {WORK / 'images.csv'}")
    print(f"split -> {SPLIT_FILE}")


if __name__ == "__main__":
    main()
