# Model card: melanotrack-3d-tbp v1 (3D body scan lesion)

**Research prototype. Not a medical device, not for clinical use.** Objective O2, on the page "3D body scan lesion" for doctors and hospital admins.

## What it does
Scores a skin lesion from 41 inputs made from the measurements of a 3D total-body scan (size, shape, colour, contrast, place on the body), age and sex. It takes a CSV file,
not a photo. It is the frozen "Model A" of `training/wp3` (gradient boosting, 200 small trees), unchanged.

**It is separate from the photo models v2 and v3:** other data, another model, another score, another cut-off. Its results are shown on their own page only. They are
not stored, not linked to a patient and never combined with a photo result.

## Test (once, 207 held-out patients, 88,516 lesions, 79 malignant)
- AUROC 0.931 (95 % interval 0.901 to 0.956).
- At the cut-off 0.168: 70 of 79 malignant lesions flagged, 9 missed.

## Limits
- **Many false alarms:** 22 % of benign lesions were flagged. About 1 in 280 flagged lesions was malignant.
- **Weaker on the head and neck:** AUROC 0.81, and 57 % of benign lesions flagged.
- The score is not a chance of cancer. The model was trained as if malignant lesions were as common as benign ones, so its scores are far too high for that.
- Trained and tested on one kind of scanner data (SLICE-3D). A value outside the training range is named on the page.
- "What moved the score" is the model run again with one group of inputs at the middle value of the training lesions. It explains the model, not the lesion.

## Checks
- **Parity** (`results/wp3_2026-12-24/website_parity.json`): the website's scorer, fed with a CSV of all 88,516 held-out lesions, gives the frozen model's score for every
  one (largest difference 2e-16) and all stored totals. Scores of single held-out lesions had never been stored, so they were compared with the frozen model file.
- **Examples:** five held-out lesions drawn with seed 0, before any score was looked at (`export_website.py examples`). They stay in `training/data/wp3/website_examples.csv`,
  outside git.

## File and licence
`model.json`, checked by SHA-256 on loading, from the release `model-3d-tbp` (`scripts/dev/download_models.ps1`).

The image classifier and outline model were trained on images from the ISIC archive. All model files are shared for research use only. They are not a medical device and must not be used for clinical decisions. Check the licence of each ISIC dataset before any other use.

This model was trained on the measurements of the ISIC 2024 SLICE-3D dataset: `results/wp3_2026-12-24/slice3d_LICENSE.txt` and `slice3d_ATTRIBUTION.txt`.
