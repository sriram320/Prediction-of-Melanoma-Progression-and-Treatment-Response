"""WP2 clinical inputs: age, sex and body site from the ISIC metadata of each lesion's last image used by v3.

Missing values stay missing (NaN for age and sex; `site_missing` = 1 for body site). See training/wp2/PROTOCOL.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3"))
from common import META, WORK  # noqa: E402

SITES = {"Head and neck": "site_head_neck", "Upper extremity": "site_upper_extremity",
         "Lower extremity": "site_lower_extremity", "Trunk": "site_trunk"}
CLINICAL7 = ["age", "sex_male", *SITES.values(), "site_missing"]
SOURCES = ("MSK", "UQ", "ViDIR")


def source_of(attribution: str) -> str:
    a = str(attribution)
    if a.startswith("Memorial Sloan Kettering"):
        return "MSK"
    if a.startswith("The University of Queensland"):
        return "UQ"
    if a.startswith("ViDIR"):
        return "ViDIR"
    return "other"


def clinical(lesion_ids) -> pd.DataFrame:
    """One row per lesion: CLINICAL7, `source`, and the raw `anatom_site_1` for the site-by-source table."""
    ids = set(lesion_ids)
    img = pd.read_csv(WORK / "images.csv")
    img = img[img.lesion_id.isin(ids) & img.used_by_v3]
    last = img.sort_values(["lesion_id", "day", "isic_id"]).groupby("lesion_id").tail(1)
    meta = pd.read_parquet(META / "ISIC_metadata.parquet", columns=["isic_id", "age_approx", "sex", "anatom_site_1"])
    x = last.merge(meta, on="isic_id", how="left")
    out = pd.DataFrame(dict(lesion_id=x.lesion_id, age=pd.to_numeric(x.age_approx, errors="coerce"),
                            sex_male=x.sex.map({"male": 1.0, "female": 0.0})))
    for site, col in SITES.items():
        out[col] = (x.anatom_site_1 == site).astype(float)
    out["site_missing"] = x.anatom_site_1.isna().astype(float)
    out["source"] = x.attribution.map(source_of).to_numpy()
    out["anatom_site_1"] = x.anatom_site_1.fillna("missing").to_numpy()
    unknown = set(x.anatom_site_1.dropna()) - set(SITES)
    assert not unknown, f"body sites not in the protocol: {unknown}"
    assert set(out.lesion_id) == ids, "a lesion has no image used by v3"
    return out.reset_index(drop=True)
