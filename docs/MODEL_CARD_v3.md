# Model card: melanotrack-longitudinal v3

**Research prototype. Not a medical device, not for clinical use.** Chosen with `MODEL_VERSION=v3`; v2 stays the default.

## What it does
Estimates the chance that a lesion is a melanoma from two or more dermoscopy photos taken on different days. **The risk is not simulated progression,
as in v2, and it is not a diagnosis.** A random forest scores 34 measurements of the lesion and its change; a small logistic model combines that with
the image classifier's melanoma probability for the latest and the highest visit. The image models are v2's, unchanged.

## Data
Real follow-up from the ISIC archive, split by patient: 6,682 lesions for training, 3,117 for calibration, 1,883 for the test. Protocol:
`training/v3/PROTOCOL.md`. Frozen model: `training/v3/frozen.json`.

## Test (once, 1,883 lesions, 20 melanomas)
- AUROC 0.897 (95 % interval 0.781 to 0.977). The latest photo alone scored 0.872: **the follow-up was not shown to add anything over the latest photo.**
- With every check on, 62 % of lesions got a category.
- **3 of the 20 melanomas were marked routine monitoring**, 9 specialist referral, and 8 got no category.
- All 20 test melanomas had been scored before by earlier models.

## Rules, all frozen
- Below 0.01005 routine monitoring, below 0.01067 shortened interval, otherwise specialist referral. The middle band is so narrow that it is rarely used.
- No category when a photo is blurred, has glare or looks unfamiliar; when no lesion is found or its outline is uncertain; when the visits cannot be
  aligned; when the five model copies disagree; or when neither or both outcomes stay possible.

## On the website
- **The rejector runs first** on every photo (v2's file, unchanged). A refused photo stops the analysis.
- **One photo per day is used**, the first dermoscopic one. Fewer than two days gives no result.
- **An uncertain outline always withholds the category.** Unlike in v2, a doctor confirming the outline does not lift this, because v3 measures with
  its own outline and the check is part of the frozen model.
- Areas are measured against the whole photo, so a different zoom also changes them.
- v3 has no attention weights, so none are shown.
- It needs about 4 seconds per visit on the development laptop (v2 less than half). An analysis longer than `INFERENCE_TIMEOUT_S` ends as a referral.
- **Agreement with the stored test scores** (`training/v3/website_parity.py`; all 20 test melanomas and 30 benign lesions, drawn with seed 0): with the
  archive files, all 50 lesions gave the same score, category and reasons. After the website's own cleaning of uploads, which saves each JPEG again, all
  50 gave the same category; one lost one of its reasons, and the largest change in a score was 0.039. The rejector refused none of them.

## Why the model gave its score
Beside each result with a category, the website says which visit and which measured changes moved the score most. Every sentence is a fixed text with
the score of a real rerun of this model (`ml_service/app/longitudinal/why.py`): one visit left out, or one property set back to its value at the first
visit. Three
inputs are not changes: the image model's melanoma estimate, the number and spacing of visits, and how closely the photos line up. They are set to
their median over the 3,101 scored calibration lesions. The effects do not add up, and they explain the model, not the lesion. A withheld result shows no score, so its reasons are shown instead,
with the visits that raised them.

**v3 leans on the number of visits.** In the demo melanoma with four visits, leaving out any one of them raises the score from 0.0106 to between 0.014
and 0.032, which is above the cut-off for specialist referral. A
likely reason, not proven: melanomas are removed soon after they are found, so their series are short. In cross-validation, stage 1 without the visit
count scored 0.828 instead of 0.880 (branch `wp2-clinical`).

## Files
`frozen.json`, five `stage1_member_*.json` and `stage2.json`, checked by SHA-256 on loading. They are not in git. `scripts/dev/download_models.ps1` downloads
them from the release `model-v3`, together with the v2 files, which v3 needs too.

The image classifier and outline model were trained on images from the ISIC archive. All model files are shared for research use only. They are not a medical device and must not be used for clinical decisions. Check the licence of each ISIC dataset before any other use.
