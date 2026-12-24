"""WP5 image list (training/wp5/PROTOCOL.md): SCIN, ISIC serial and MILK10k images with their development/test half.

Run with D:\\ml-venv\\Scripts\\python.exe from the repository root. Writes training/data/wp5/manifest.csv (git-ignored).
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "training" / "data"
WORK = DATA / "wp5"


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def half(unit: str) -> str:
    return "test" if int(md5("wp5:" + unit), 16) % 2 else "dev"


def scin() -> pd.DataFrame:
    root = DATA / "datasets" / "scin"
    c = pd.read_csv(root / "scin_cases.csv")
    rows = []
    for r in c.itertuples():
        for i in (1, 2, 3):
            p = getattr(r, f"image_{i}_path")
            if isinstance(p, str):
                f = root / p.removeprefix("dataset/")
                rows.append(dict(case=str(r.case_id), index=i, path=str(f), name=Path(p).stem,
                                 shot=getattr(r, f"image_{i}_shot_type"), exists=f.exists()))
    d = pd.DataFrame(rows)
    missing = int((~d.exists).sum())
    d = d[d.exists]
    # union-find: cases that share an image file stay together
    parent = {k: k for k in d.case.unique()}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for _, g in d.groupby("path"):
        cases = list(g.case)
        for other in cases[1:]:
            parent[find(other)] = find(cases[0])
    d["unit"] = [find(k) for k in d.case]
    print(f"SCIN: {d.case.nunique()} cases, {d.path.nunique()} images; {missing} listed image file(s) missing; "
          f"{d.unit.nunique()} units after grouping cases that share a file")
    return d.drop(columns="exists").assign(set="scin")


def serial() -> pd.DataFrame:
    meta = DATA / "isic_serial" / "meta"
    img = pd.read_csv(DATA / "v3" / "images.csv")
    sp = pd.read_csv(REPO / "training" / "v3" / "split.csv")
    g19 = set(pd.read_csv(meta / "ISIC_2019_Training_GroundTruth.csv").image)
    g20 = set(pd.read_csv(meta / "ISIC_2020_Training_GroundTruth_v2.csv").image_name)
    ok = set(sp[sp.split.isin(["calibration", "test"])].lesion_id)
    d = img[img.lesion_id.isin(ok) & ~img.isic_id.isin(g19 | g20) & (img.isic_id.str[5:].astype(int) > 16072)].copy()
    d["k"] = [md5("wp5img:" + i) for i in d.isic_id]
    d = d.sort_values("k").groupby("lesion_id").head(1)
    print(f"ISIC serial: {len(d)} images (one per lesion), {d.patient_id.nunique()} patients")
    return pd.DataFrame(dict(set="serial", case=d.lesion_id, index=1, path=d.path, name=d.isic_id, shot="", unit=d.patient_id))


def milk() -> pd.DataFrame:
    import zipfile
    root = DATA / "datasets" / "milk10k"
    m = pd.read_csv(root / "MILK10k_Training_Metadata.csv")
    m = m[m.image_type == "dermoscopic"]
    with zipfile.ZipFile(root / "MILK10k_Training_Input.zip") as z:
        names = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}
    d = m[m.isic_id.isin(names)]
    z = root / "MILK10k_Training_Input.zip"
    print(f"MILK10k: {len(d)} dermoscopic images, {d.lesion_id.nunique()} lesions")
    return pd.DataFrame(dict(set="milk", case=d.lesion_id, index=1, path=[f"{z}::{names[i]}" for i in d.isic_id],
                             name=d.isic_id, shot="", unit=d.lesion_id))


def sample(d: pd.DataFrame) -> pd.DataFrame:
    """Amendment 1: development half, seed 0, one image per case: 500 SCIN, 250 serial, 250 MILK10k."""
    rng = np.random.default_rng(0)
    dev = d[d.half == "dev"]
    s = dev[dev["set"] == "scin"].sort_values(["case", "index"])
    cases = rng.choice(np.array(sorted(s.case.unique())), 500, replace=False)
    groups = {c: g for c, g in s.groupby("case")}
    picked = [groups[c].iloc[[rng.integers(len(groups[c]))]] for c in cases]
    for name in ("serial", "milk"):
        x = dev[dev["set"] == name].sort_values("name")
        picked.append(x.iloc[np.sort(rng.choice(len(x), 250, replace=False))])
    return pd.concat(picked, ignore_index=True)


def main():
    d = pd.concat([scin(), serial(), milk()], ignore_index=True)
    d["half"] = [half(str(u)) for u in d.unit]
    WORK.mkdir(parents=True, exist_ok=True)
    d.to_csv(WORK / "manifest.csv", index=False)
    sm = sample(d)
    sm.to_csv(WORK / "sample.csv", index=False)
    print("sample:", sm.groupby("set").size().to_dict())
    print(d.groupby(["set", "half"]).size().to_string())


if __name__ == "__main__":
    main()
