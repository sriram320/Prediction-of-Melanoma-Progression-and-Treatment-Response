"""Example files for the page "Treatment response on CT": five patients drawn with seed 0, whatever their result is.
Rules: docs/CT_RESPONSE_RULES.md. The files stay out of git (training/data/ is git-ignored). Licence: CC BY-NC 4.0.

  python training/ctresponse/examples.py [folder of the mirror, default D:/datasets/longct_hf]
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

CORRUPTED = "01161aaa0b 0e51011a4c 65cfedc125 7ef605fc8d 8d3bba7425 e165421110 ebf11048b1".split()
SOURCE = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/datasets/longct_hf")
TARGET = Path(__file__).resolve().parents[1] / "data" / "wp8" / "examples"

ids = sorted({p.name.split("_")[0] for p in (SOURCE / "masks").glob("*.nii.gz")} - set(CORRUPTED))
drawn = [str(i) for i in np.random.default_rng(0).choice(ids, 5, replace=False)]
with zipfile.ZipFile(SOURCE / "meta" / "metadata_files.zip") as tables:
    for n, pid in enumerate(drawn, 1):
        folder = TARGET / f"example_{n}"
        folder.mkdir(parents=True, exist_ok=True)
        for mask in (SOURCE / "masks").glob(f"{pid}_*.nii.gz"):
            shutil.copyfile(mask, folder / mask.name)
        (folder / f"{pid}.csv").write_bytes(tables.read(f"{pid}/inputsTr/{pid}.csv"))
print(f"5 of {len(ids)} patients in {TARGET}")
