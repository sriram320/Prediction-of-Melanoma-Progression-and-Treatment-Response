# WP3 protocol: 3D total-body-photography lesion characteristics (objective O2)

Written 23 Dec 2026 on branch `wp3-3dtbp`, **before the data was downloaded or any model was fitted**. Counts that
depend on the data are filled in by the run and reported in `results/wp3_2026-12-24/results.md`. Nothing in v2, v3
or the website changes.

## Data
- **Dataset:** ISIC 2024 Challenge, SLICE-3D. These are 15 × 15 mm lesion tiles cropped from 3D total-body photographs
  (Vectra WB360), with Canfield's 3D-TBP lesion measurements.
- **Official source only**, the ISIC archive bucket (the challenge URLs redirect there):
  - `https://isic-archive.s3.amazonaws.com/challenges/2024/ISIC_2024_Training_Input.zip` (1.24 GB);
  - `ISIC_2024_Training_GroundTruth.csv`;
  - `ISIC_2024_Training_Supplement.csv` (metadata).
- **Amendment, 23 Dec 2026, before any model was fitted:** the supplement holds only the diagnosis columns. The
  3D-TBP measurements, patient ID, age, sex and body site are in `metadata.csv` inside the image zip, which also holds
  `LICENSE.txt` and `ATTRIBUTION.txt`. The run reads `metadata.csv` from the zip, adds the supplement's columns by
  `isic_id`, and copies both text files into the results.
- **Storage:** `training/data/wp3/`, git-ignored. The images are read from the zip and not extracted.
- **Licence and attribution:** recorded per image from the metadata (`attribution`, `copyright_license`, as CC-BY-NC
  or CC-BY), and summarised in the results. Citation: International Skin Imaging Collaboration, *SLICE-3D 2024
  Challenge Dataset* (doi:10.34970/2024-slice-3d).
- **Target:** malignant = 1, benign = 0, from the ground-truth file.
- **Melanoma** is reported separately: malignant lesions whose `iddx_full` contains "Melanoma", scored against benign
  lesions.

## Split by patient (fixed now)
- **How:** patients are sorted by md5("wp3:" + patient id) within two strata: patients with at least one malignant
  lesion, and patients with none. Every 5th patient in each stratum is **held out**, which is 20 %; the rest are
  **training patients** (80 %).
- **The held-out patients are not read, scored or used in this work package.** Only their counts are reported.

## Inputs
**Model A** uses:
- the 3D-TBP measurements: every `tbp_lv_*` column except the two below;
- `clin_size_long_diam_mm`;
- age (`age_approx`);
- sex (1 male, 0 female, missing kept);
- body site (`anatom_site_general`, one indicator per site plus `site_missing`);
- tile type (1 = XP lighting, 0 = white). This is an acquisition setting.

**Excluded, because they reveal the diagnosis or the source, or are another model's output:**
- `iddx_full` and `iddx_1` to `iddx_5`;
- `mel_mitotic_index` and `mel_thick_mm`;
- `lesion_id`, which is present mostly for biopsied lesions;
- the target, `isic_id` and `patient_id`;
- `attribution` and `copyright_license`, which identify the source;
- `image_type`;
- `tbp_lv_dnn_lesion_confidence` and `tbp_lv_nevi_confidence`, which are outputs of Canfield's neural network and not
  measurements;
- `tbp_lv_location` and `tbp_lv_location_simple`, because body site is already in.

The run asserts that no selected column name contains `iddx`, `mel_`, `lesion_id`, `target`, `malignant`,
`attribution` or `license`, and lists every column used.

**Model B** = Model A + 2 features from the existing image classifier (EfficientNet-B3, v2 model files, unchanged):
- the logit of the melanoma probability, averaged over 2 views as in v2;
- the out-of-distribution distance.

The tiles are not dermoscopy, so the classifier is outside the data it was trained on. That is reported, not fixed.

## Cross-validation (training patients only)
- **Folds:** 5 patient-grouped folds, using Vyshnavi's `folds()` with seed 0 and malignant patients spread evenly.
  Only one repeat, to fit in the night.
- **Grid:**
  - logistic regression with `C` ∈ {0.01, 0.1, 1}. This is the v3 pipeline: median imputation plus indicators,
    scaling and balanced class weights.
  - gradient boosting: `HistGradientBoostingClassifier` with `max_depth` ∈ {3, 6}, `max_iter` ∈ {200, 500},
    learning rate 0.05, `min_samples_leaf` 50, `l2_regularization` 1, balanced class weights, no early stopping and
    seed 0.
- **Criterion:** pooled out-of-fold AUROC. On a tie within 0.005, logistic is preferred.
- **Also reported:** the ISIC 2024 metric (partial AUC above 80 % sensitivity), AUPRC and the melanoma AUROC.

## Model A against Model B (fixed now)
- **Subset:** every malignant lesion of the training patients, plus 30,000 benign lesions drawn at random from them
  (seed 0).
- **Comparison:** on this subset, Model A and Model B are cross-validated with the same 5 patient folds and the
  setting chosen for Model A. No new choice is made.
- **Reported:**
  - the paired AUROC difference (B − A), with a 95 % interval from 2,000 patient-bootstrap resamples (seed 0);
  - the classifier probability alone on the same lesions.
- **No decision rule.** This is descriptive.

## Results by body site and shortcut check
- **By site:** out-of-fold AUROC of the chosen Model A per `anatom_site_general`, with counts. A site with fewer than 5
  malignant lesions gets counts only.
- **Shortcut check:** AUROC of the attribution (source) alone, from a logistic model with the same folds, and Model A
  AUROC within each source.

## SHAP for Model A
- **Model:** the chosen Model A, refitted on all training patients.
- **Method:**
  - for a tree model, the numpy TreeSHAP from WP2 (`training/wp2/treeshap.py`), on the log-odds scale, with node
    counts as weights;
  - for a logistic model, exact linear SHAP.
- **Checks:** local accuracy (to within 1e-9) and a brute-force check, as in WP2.
- **Lesions explained:** all malignant lesions of the training patients plus 5,000 random benign ones (seed 1). These
  are in-sample, which is stated.
- **Figures:** a summary dot plot and the mean |SHAP|.

## Output and limits
- **Output:** `results/wp3_2026-12-24/` with `results.json`, `results.md` and `figures/`. The classifier features and
  model files stay in `training/data/wp3/`, git-ignored.
- **Limits:**
  - malignant lesions are about 0.1 % of tiles;
  - one cross-validation repeat;
  - cross-validation results are for model choice and are not a held-out evaluation;
  - Model B uses a dermoscopy classifier on non-dermoscopic tiles.
