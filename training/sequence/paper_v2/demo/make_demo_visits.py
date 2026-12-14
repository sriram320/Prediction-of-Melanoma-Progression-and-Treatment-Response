"""Regenerates the photos of the two simulated demo patients from the local ISIC images. Writes only to
training/data/demo_simulated (git-ignored): never commit the photos.

Each lesion is the first scored test lesion, in file order, that has at least three visits and the same category in the
paper evaluation and on the website:
  ISIC_0000046  changing melanoma, specialist referral
  ISIC_0000001  benign without suspicious change, routine monitoring
The visits are those of the test scenario (seed 10000), made by the simulator of build_sequences.py. Run
parity/export_timelines.py once before; it lists them. Then add the patients with
`python -m app.scripts.seed_simulated_demo` (from backend/).

  D:/ml-venv/Scripts/python training/sequence/paper_v2/demo/make_demo_visits.py
"""
import sys
import zlib
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[k]) for k in (1, 2)]  # paper_v2, training/sequence

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import build_sequences as B  # noqa: E402
from common import IMG, REPO  # noqa: E402
from lib import DATA, load_json, save_json  # noqa: E402

OUT = REPO / "training" / "data" / "demo_simulated"
LESIONS = [("ISIC_0000046", "melanoma, changing", "specialist_referral"),
           ("ISIC_0000001", "benign, no suspicious change", "routine_monitoring")]


def main():
    listed = DATA / "parity" / "reference.json"
    if not listed.exists():
        raise SystemExit("Run training/sequence/paper_v2/parity/export_timelines.py first")
    timelines = {r["image_id"]: r for r in load_json(listed)["v2"]}
    entries = []
    for image_id, truth, category in LESIONS:
        r = timelines[image_id]
        assert r["truth"] == truth and r["category"] == category, r
        img = np.asarray(Image.open(IMG / f"{image_id}.jpg").convert("RGB"))
        rng = np.random.default_rng(zlib.crc32(f"{image_id}|{r['version']}|s3".encode()))  # as build_sequences.run
        params = B.sequence_params(rng, r["version"], int(truth.startswith("melanoma")))
        visits = list(B.simulate(img, B.source_mask({"image_id": image_id}, img), params, rng))
        (OUT / image_id).mkdir(parents=True, exist_ok=True)
        files = []
        for t in r["t"]:
            Image.fromarray(visits[t]["img"]).save(OUT / image_id / f"visit_{t}.png")
            files.append({"file": f"{image_id}/visit_{t}.png", "month": visits[t]["month"]})
        entries.append({"image_id": image_id, "truth": truth, "visits": files})
        print(image_id, truth, len(files), "visits")
    save_json(OUT / "demo.json", entries)
    print("written to", OUT)


if __name__ == "__main__":
    main()
