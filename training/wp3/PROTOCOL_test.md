# WP3 test protocol: Model A on the SLICE-3D held-out patients (scored once)

Written 24 Dec 2026 on branch `wp3-3dtbp`, **before the held-out patients are scored**. Nothing in this file is
chosen from held-out results.

## What is fixed
- **Model:** Model A exactly as chosen in the overnight cross-validation (`results/wp3_2026-12-24/results.md`):
  `HistGradientBoostingClassifier` with `max_depth=3`, `max_iter=200`, `learning_rate=0.05`, `min_samples_leaf=50`,
  `l2_regularization=1.0`, balanced class weights, no early stopping, `random_state=0`. Inputs are the 41 columns of
  `training/wp3/wp3.py` `features()`. No diagnosis, lesion-ID, attribution or licence column is used (the script asserts
  this).
- **Training:** all training patients (80 % of patients, stratified by malignancy). The held-out patients are not
  used for any choice.
- **Cut-off:** fixed from the training patients' **out-of-fold** scores (5 patient folds, seed 0), at **90 %
  sensitivity** for malignant lesions: the cut-off is the 10th percentile of out-of-fold scores of malignant lesions,
  so a lesion scoring at or above it is flagged. The achieved out-of-fold sensitivity is reported beside it.
- **Freeze:** the fitted model is saved under `training/data/wp3/` (git-ignored). Its SHA-256 and the cut-off are
  written to `training/wp3/frozen_model_A.json` and committed **before** scoring.
- **Reproduction check before freezing:** the out-of-fold AUROC recomputed for this setting must equal the value in
  `results/wp3_2026-12-24/cv_model_A.csv` to within 1e-9, or the run stops.

## Scoring (once)
- The held-out patients (about 20 % of patients) are scored with the frozen model. The script refuses to run if the
  results file already exists, so the score cannot be repeated with another setting.
- **Reported, with 95 % patient-bootstrap intervals (2,000 resamples of patients, seed 0):**
  - AUROC of malignant against benign;
  - pAUC above 80 % sensitivity (the ISIC 2024 metric, range 0 to 0.2);
  - AUPRC;
  - melanoma against benign (melanoma lesions against benign lesions only);
  - sensitivity and specificity at the frozen cut-off, for malignant and for melanoma.
- **By body site** (`anatom_site_general`) and **by source** (`attribution`): counts, malignant counts, AUROC where at
  least 5 malignant lesions, and specificity at the cut-off. Sites or sources with fewer than 5 malignant lesions get
  counts only.
- **Not reported as a result:** any model other than Model A, any other cut-off, and any change to the model after
  scoring. Model B is not scored here.

## Limits stated in advance
- The held-out set has few melanomas, so the melanoma intervals will be wide.
- Source and body site are partly confounded, as in WP2: results by source describe the data, not a cause.
- SLICE-3D tiles are 15 × 15 mm lesion crops from 3D total-body photographs. Results apply to that kind of image only.
