# External datasets: download, count and overlap check (no training)

Written 23 Dec 2026 on branch `datasets-audit`, before anything was downloaded. **No model is trained or scored on
these datasets.** Files go to `training/data/datasets/`, which is git-ignored. Every download is skipped if it would
leave less than 10 GB free.

| Dataset | Official source | What is downloaded |
|---|---|---|
| MILK10k | ISIC archive: `https://isic-archive.s3.amazonaws.com/challenges/milk10k/` | `MILK10k_Training_Input.zip`, `_GroundTruth.csv`, `_Metadata.csv`, `_Supplement.csv` (about 0.33 GB) |
| PAD-UFES-20 | ISIC archive: every image attributed to "Federal University of Espírito Santo (UFES)" in the ISIC metadata snapshot already on disk; images from `https://isic-archive.s3.amazonaws.com/images/<isic_id>.jpg`, the same as v3 | 2,298 images |
| SCIN | Google: `github.com/google-research-datasets/scin`; data in the public bucket `gs://dx-scin-public-data` over HTTPS | `dataset/*.csv`, `dataset/images/` (10,379 files, 12.6 GB), plus the repository's `LICENSE` and `README.md` |

## Reported
- **Per dataset:**
  - the number of images, lesions or cases;
  - the diagnoses or conditions with their counts;
  - the image types;
  - the licence or licences, with attribution, from the metadata or the licence file.
- **For MILK10k and PAD-UFES-20, the overlap with data already used:**
  - **By ISIC image ID:** against the v3 serial images (`training/data/v3/images.csv`), the ISIC 2019 and ISIC 2020
    ground-truth lists (the image classifier's training sources), and the SLICE-3D metadata if WP3 downloaded it.
  - **By file hash (MD5 of the file bytes):** against the 42,315 v3 serial images on disk. ISIC re-encodes images, so
    byte equality only finds exact copies. A zero count does not rule out the same lesion under another ID.
  - **By ISIC patient and lesion ID:** against the v3 serial lesions and patients, where the metadata has them.
- For SCIN, its licence terms are copied into the results word for word, as published in the repository.

## Output
- `results/datasets_2026-12-24/` with `results.json` and `results.md`, committed on `datasets-audit` and not pushed.
- The downloaded data stays out of git.
