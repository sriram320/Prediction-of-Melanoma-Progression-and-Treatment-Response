# Model v3: evaluation protocol (approved 22 Dec 2026)

Status: **approved on 22 Dec 2026**, amended on 23 Dec 2026 (section f, disagreement measure), with:
- split T3;
- one view for features in training and serving;
- the disagreement check with patient-level resampling;
- all 6,642 benign lesions of pool C;
- v2 run on every test lesion;
- rule **R2** for the five classifier features, with the additions in (b2).

Nothing has been trained and no image has been downloaded. The choices are fixed in a committed
`training/v3/frozen.json` **before** any test lesion is scored. Test lesions are scored once. Every result is
reported, good or bad, with 95 % patient-bootstrap intervals.

v3 is added beside v2 (`MODEL_VERSION=v3`). v2, its files, the `models-v2` release, `results/paper_v2_2026-12-13/`
and `vyshnavi/` do not change.

## 0. Data

**Source:**
- The public ISIC archive metadata snapshot `snapshots/ISIC_metadata.parquet` (dated 10 Dec 2026, 581,002 images),
  SHA-256 `faee5ce229c9923914b0ea5ffb7c069eae3d2e19730849f42abd1a2a68d99134`.
- The ISIC 2019 and ISIC 2020 training ground-truth tables, used by the leakage guard:
  - ISIC 2019: SHA-256 `aa88e963…5cdcd`
  - ISIC 2020: SHA-256 `a1c7c97c…c4e`
- All are in `training/data/isic_serial/meta/`, which git ignores.

**Serial lesion:** a `lesion_id` with dermoscopic images on two or more `acquisition_day`s. This is Vyshnavi's
definition (`vyshnavi/training/temporal/isic_serial.py`), so the labels and the lesion set are the same as hers.

**Label:**
- 1, melanoma: `diagnosis_3` contains "melanoma" but not "atypical" (in situ, invasive or not specified).
- 0, benign: `diagnosis_1` is "Benign".
- A lesion is melanoma if any of its images says so. No serial lesion is left unlabelled.

**Size:** 11,682 serial lesions from 1,135 patients and 42,315 images, of which 82 lesions are melanomas (66
patients).

**Images by source:**
- University of Queensland: 8,228 lesions
- ViDIR (Vienna): 2,244
- Memorial Sloan Kettering: 744
- MEL-SELF trial: 466

**Licences, per image in the metadata:**
- CC-BY: 33,363 images
- CC-BY-NC: 4,874 (non-commercial)
- CC-0: 4,078

Each image's attribution and licence are written into the v3 manifest and listed in the results folder, as in
`vyshnavi/results/real_followup_isic_2026-12-20/images.csv`. Use is research only.

**Clinical data in the metadata (for WP2):**
- Age is missing for 0.3 % of lesions and sex for 0.3 %.
- Body site is missing for 14.8 %.
- Fitzpatrick skin type is missing for 97.3 %. Of the 312 lesions that have it, 301 are type I or II and none is
  V or VI.

## (b) Leakage first, because it decides the split

**Which models saw which images:**
- **The outline model (U-Net)** trained on the ISIC 2017 training split plus ISIC 2018 Task 1
  (`ml_service/models/melanotrack-longitudinal/v2/segmentation.json`).
- **The image classifier (EfficientNet-B3)** used ISIC 2017 plus ISIC 2019 and 2020, split by group
  (`classifier.json`; `training/notebooks/02_classifier_effnet.py`, `assign_splits`):
  - training: 80 % of the 2019/2020 groups
  - validation: 10 %, used to choose the epoch and the temperature
  - internal test: 10 %, never trained or selected on
- **The v2 sequence model** used ISIC 2017 lesions only.

**Overlap with the serial lesions:**
- **No serial image is in ISIC 2017, ISIC 2019 or the ISIC 2018 Task 1 range** (image IDs up to ISIC_0016072).
- **9,136 serial images are in ISIC 2020 training.** For ISIC 2020, the classifier's group is `"20:" + patient_id`
  and its fold is `md5(group) % 10`: 0 is internal test, 1 is validation and 2-9 is training.

So the patients fall into three pools:

| Pool | Patients | Lesions | Melanomas (patients) | Images |
|---|---|---|---|---|
| A: Vyshnavi's 208 test patients, all their serial lesions | 208 | 2,580 | 34 (24) | 9,826 |
| B: other patients, no image in the classifier's training fold | 327 | 2,420 | 8 (8) | 9,048 |
| C: other patients, at least one image the classifier trained on | 600 | 6,682 | 40 (34) | 23,441 |

**Notes on the pools:**
- **Pool A** holds her 634 test lesions (34 melanomas) plus 1,946 benign lesions of the same patients that she
  sampled out and never scored. All 2,580 are clean: no image is in any model's training data.
- **Pool B's 8 melanomas:** 5 have images only in the classifier's internal test fold, and 3 only in its validation
  fold. The fold is exact unless the classifier's near-duplicate grouping merged that patient with another group.
  Its index file (`index.csv`, in the training cache on Google Drive) would settle this. It is not on this laptop.
- **Pool C:** the 40 melanomas of the classifier-trained patients are 40 of the 48 melanomas outside Vyshnavi's test
  patients.

**Options for the leaked lesions:**

| Option | Training melanomas | Clean calibration melanomas outside pool A | Verdict |
|---|---|---|---|
| Exclude every lesion with an image the classifier trained on | 8 (pool B only) | 0 | Not workable: 8 melanomas cannot train a model, and nothing is left to calibrate on |
| **Keep them for training only; fit cut-offs and conformal sets only on clean patients** | **40 (pool C)** | 8 (pool B), plus part of pool A, see (a) | **Proposed** |

**What leakage does to the classifier score:** on pool C, the single-image melanoma probability is optimistic,
because the classifier saw those images. A model trained there may lean on it too much. This is why Vyshnavi's
cut-offs, taken from training cross-validation, came out at 0.0106. Fitting the cut-offs and the conformal sets only
on clean patients corrects the calibration, but not any over-reliance. The comparison with the "change only" model
on the clean test set shows how large that is.

### (b2) Features that use the image classifier's output: rule R2 (approved)

**Five of the 39 features come from the image classifier.** Pool C patients have at least one image the classifier
trained on, so on pool C these five values are in-sample:

| Feature | How it uses the classifier |
|---|---|
| `p_last`, `p_max`, `p_first` | The classifier's melanoma probability (directly) |
| `logit_change_per_year` | Derived: logit of `p_last` minus logit of `p_first`, per year |
| `emb_distance` | Derived: cosine distance between the classifier's embeddings at the first and last visit |

**The other 34 features do not use the classifier:**
- `months` and `n_visits`;
- `log_area_frac_change`, `chg_pattern_max_step` and the six `chg_` alignment features;
- the 12 `d_` and 12 `last_` measurements.

They come from the outline model (U-Net) masks, the aligner and the pixels (`ml_service/app/longitudinal/features.py`,
`describe`). The U-Net never saw a serial image.

Vyshnavi's "change only" model includes `logit_change_per_year` and `emb_distance`, so it is not free of the
classifier.

**Rule (approved 22 Dec 2026; fixed before training; no test lesion was used to choose it):**
- **R2, two stages.**
  - **Stage 1:** a model on the 34 classifier-free features, trained and chosen on pool C exactly as in (d). No
    in-sample classifier value enters it.
  - **Stage 2:** an L2 logistic regression with a fixed input set: `logit(p_last)`, `logit(p_max)` and the stage-1
    logit score.
    - It is fitted only on clean patients, the calibration set. Its strength is fixed in advance at `C = 1.0` on
      standardised inputs, because tuning on 22 melanomas would fit noise.
    - **Scaling and imputation are fitted inside each fold only.** In the cross-fitting, the standardisation of
      stage 2's inputs is fitted on the 4 training folds, never on the held-out fold. In the final refit, it is
      fitted on all calibration patients.
    - Cut-offs, conformal quantiles and the disagreement limit are fitted on **out-of-fold** stage-2 scores: 5
      patient-grouped folds inside the calibration set, melanoma patients spread evenly, seed 0.
    - The final stage 2 is refitted on all calibration patients.
  - **Bootstrap copies:** the 5 patient-bootstrap copies of stage 1 each go through the same fixed stage 2. The
    disagreement check is measured on these 5 **final** scores, not on the stage-1 scores.
  - **Weakness:** stage 2 has 22 melanomas for 3 coefficients, and calibration is used twice (stage 2 and cut-offs),
    which the cross-fitting handles but at a cost in precision.

**Reported beside the primary result, always and whatever the results:**
- **Primary v3 result:** stage 2.
- **Comparators, on the same test lesions:**
  - stage 1 alone (no classifier input);
  - `p_last` alone (single image);
  - v2;
  - Vyshnavi's model, on the 463 of her lesions in test.
- **Main comparison:** the paired AUROC difference, stage 2 minus `p_last`, with a 95 % patient-bootstrap interval.
  **If the interval includes zero, the report says that follow-up was not shown to add anything over the latest
  image.**
- **The primary model is not changed after the test results are seen.**

**Alternatives that were considered:**
- **R0: keep all 39 on pool C as they are.** Calibration on clean patients corrects the cut-offs but not a model
  that has learnt to trust an almost perfect in-sample probability. This is Vyshnavi's setup, and it gave her a
  0.0106 cut-off.
- **R1: drop the five features.** There is no leakage at all, but the single image, the strongest signal on clean
  data (AUROC 0.893 in her test), is lost from v3. It is still reported as a comparator.
- **R3: retrain the classifier without the serial patients.** This is clean, but it means many hours on a GPU
  (Colab) and changes an image model that v2 shares. It is out of scope here.

**Feature sets reported in (g) under R2:**

| Set | Features |
|---|---|
| "single image" | `p_last` |
| "classifier-free" | stage 1 alone, 34 features |
| "change only" | the 22 change features without the classifier: the 24 of (c) minus `logit_change_per_year` and `emb_distance` |
| "image + change" | stage 2, the v3 model |

### (b3) Overlap with v2's sequence model

**Pool A:** none of its images was in v2's sequence-model data (`training/sequence/paper_v2/split_grouped.csv`), so
the v2 comparison on test is clean.

**Pool B:** 127 images were in that data. They are 127 lesions, including 4 melanomas, from 31 patients:
- 69 in its training split
- 39 in its validation split
- 19 in its calibration split

**Pool C:** 7 images, none of them a melanoma.

v3 does not use the sequence model, so this does not affect v3. These are ISIC 2020 images that the classifier had
only in its validation or internal test fold. Count: `training/v3/count_pools.py`.

## (a) Split by patient

**A cleaner test set than Vyshnavi's cannot be built from ISIC.** Her guard kept every clean serial melanoma, so all
34 clean melanomas are in her 634. Every other serial melanoma (48) has an image the classifier saw in training,
validation or internal test. A cleaner test set needs new data, such as the UQ dataset (a person must accept its
agreement) or another clinic. That goes under "next steps".

**Calibration must come partly from pool A.** Pool B alone has 8 melanomas. A class-conditional conformal quantile
at 90 % needs at least 9 points per class: with n = 8, the index ⌈(n+1)·0.9⌉ = 9 is above n. So the melanoma set
would always include melanoma, and almost every lesion would end with no category.

**Options:**

| Option | Calibration (pools) | Calibration melanomas | Test | Test melanomas (patients) | Of Vyshnavi's 634 in test |
|---|---|---|---|---|---|
| T1: her 634 untouched as test | B | 8 | A | 34 (24) | 634 |
| T2: pool A split in half | B + half of A | 28 | half of A: 1,402 lesions, 104 patients | 14 (12) | 345 |
| **T3: pool A split one third / two thirds** | **B + one third of A** | **22** | **two thirds of A: 1,883 lesions, 138 patients** | **20 (16)** | **463** |

- **T1:** not workable for (e), because the conformal quantile is infinite.

**Proposed: T3.** This explicitly allows part of Vyshnavi's test patients to be used for calibration:
- 171 of her lesions (14 melanomas, 70 patients) move to calibration. That fixes cut-offs and conformal sets, not
  the model.
- The other 463 of her lesions stay in test. They are reported as **used before**: scored once by her model and once
  by v2, with no v3 choice made on them.
- The test set also holds 1,420 lesions that were never scored.

**How pool A is split:**
- Patients are split into two strata: those with at least one melanoma, and those without.
- Within each stratum, patients are sorted by `md5("v3-split:" + patient_id)`.
- The 1st, 4th, 7th … patient in each stratum goes to calibration; the rest go to test.
- The split used labels only, never a model score. The counts above come from this rule.

**Training and validation:**
- **Training:** pool C, all 6,682 lesions (40 melanomas).
- **Model choice:** no separate validation split, because 40 melanomas cannot be divided further without losing the
  cross-validation. Model choice and every hyperparameter come from patient-grouped cross-validation inside pool C:
  - 5 folds, with melanoma patients spread evenly;
  - repeated 3 times with seeds 0, 1 and 2.

**Final split:**

| Set | Pools | Patients | Lesions | Melanomas |
|---|---|---|---|---|
| Training (with CV for model choice) | C | 600 | 6,682 | 40 |
| Calibration (cut-offs, conformal sets, disagreement limit) | B + one third of A | 397 | 3,117 | 22 |
| Test (scored once) | two thirds of A | 138 | 1,883 | 20 |

**What the test set is made of:**
- **All 20 test melanomas are among Vyshnavi's 634 and were scored before,** by her model and by v2. They come from
  16 patients.
- **The 1,420 new test lesions are all benign.** They add only to specificity, never to sensitivity.
- **Reporting:** results are reported on all 1,883 test lesions. Specificity, the category table and the share given
  a category are also reported separately on the 1,420 new lesions and on the 463 seen before.

## (c) Inputs

**Vyshnavi's lesion-centred aligner, unchanged** (`vyshnavi/real_followup/align.py`, copied into the ml-service for
serving):
- 256 px crop at 2× the lesion's equivalent diameter.
- Two orientations, as taken and mirrored.
- ECC refinement, rigid then affine.
- Accepted at NCC ≥ 0.5.

**Which image is a visit:** one image per lesion and acquisition day. When a day has several images, the one with
the smallest ISIC ID is used. (v2's comparison run passes every image, as Vyshnavi's `evaluate_real.py` does.)

**Decoding:** PIL's JPEG draft mode at (1500, 1500), as in her `extract.py`. The v3 adapter decodes the same way.

**Per visit:**
- **Image analysis:** the v2 image models (`app.longitudinal.vision.Vision`) with **one view**, as in her
  extraction, on the image downscaled to at most 1,500 px on its longest side.
- **The website does the same for v3 features,** so training and serving match. v2's website-against-paper gap
  (94.9 % agreement) came from different view counts.
- **The 8-view analysis** is used only for the safety checks in (f): outline confidence, and the
  unfamiliar-image distance (v2 measures that on the 8-view embedding). It runs on calibration and test visits and
  in the website, never as a model input.

**The 39 lesion features**, from her `lesion_features()` (`vyshnavi/real_followup/train.py`):

| Group | Features |
|---|---|
| Image (3) | `p_last`, `p_max`, `p_first`: single-image melanoma probability at the last visit, its maximum over visits, and at the first visit |
| Change (24) | `logit_change_per_year`; `emb_distance` (cosine distance of the classifier embedding, first to last); `months`; `n_visits`; `log_area_frac_change` (zoom-confounded, kept so the model can learn to ignore it); `chg_pattern_max_step` (largest pattern change between consecutive visits); first to last after alignment: `chg_pattern_change`, `chg_outline_iou`, `chg_new_area_frac`, `chg_lost_area_frac`, `chg_align_ncc`, `chg_align_ok`; last minus first: `d_asymmetry`, `d_compactness`, `d_radial_cv`, `d_solidity`, `d_colour_heterogeneity`, `d_n_colours`, `d_dark_frac`, `d_blue_gray_frac`, `d_dE_skin`, `d_L_std`, `d_glcm_contrast`, `d_lbp_entropy` |
| Last visit (12) | `last_` + the same 12 measurements |

**Feature sets compared:** they depend on the rule for the five classifier features, which is open; see (b2).

Clinical data (age, sex, body site) is left out here and is WP2.

## (d) Model candidates and choice

Under R2, everything in this section is **stage 1**, on the 34 classifier-free features. Stage 2 is fixed in (b2).

All candidates are fitted with scikit-learn **1.5.2** (pinned; `D:\ml-venv`), with balanced class weights.

| Family | Grid |
|---|---|
| Gradient boosting (`HistGradientBoostingClassifier`, missing values native) | `max_depth` {2, 3, 4} × `learning_rate` {0.03, 0.1} × `max_iter` {100, 300} × `l2_regularization` {0, 1}; `min_samples_leaf` 20 |
| L2 logistic regression (standardised; missing values replaced by the training-fold median, plus one indicator per feature that can be missing) | `C` {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1} |
| Random forest (`RandomForestClassifier`, 300 trees, missing values native) | `max_depth` {4, 6, none} × `min_samples_leaf` {5, 20} × `max_features` {sqrt, 0.3} |

**How the model is chosen:**
- **Criterion:** the mean out-of-fold AUROC over the 3 × 5 patient-grouped folds in pool C. The best setting is
  taken within each family, then the best family.
- **Tie-break:** a family within 0.005 of the best is preferred in this order: logistic, then boosting, then forest.
- **Final model:** the chosen setting is refitted on all of pool C as **5 members** on 5 patient-bootstrap resamples
  (seeds 0-4). Their mean is the risk, and their spread feeds the disagreement check in (f).

**Vyshnavi's `alpha=10.0`:**
- `vyshnavi/real_followup/train.py` line 99 builds `LogisticRegression(alpha=10.0, …)`. No scikit-learn release
  accepts `alpha`: 1.5.2 here raises `TypeError`, and the newest, 1.9.1, takes `C` (and `l1_ratio`) only.
- Her README and comments call the model "L2 logistic regression" and never define `alpha`. Her only other `alpha` is
  the ridge penalty in `vyshnavi/melanotrack_addons/treatment.py` (`fit_ridge`, which adds `alpha · I` to `XᵀX`).
- So she most likely meant an L2 penalty strength.
- **Her committed `train.py` cannot run as written**: building the logistic model raises `TypeError`. Her logistic
  results (`cv: "single image / logistic": 0.981`, `"change only / logistic": 0.887`,
  `"image + change / logistic": 0.966` in `vyshnavi/results/real_model_isic_2026-12-21/results.json`) therefore
  **cannot be reproduced from the repository**. The code that produced them is not the committed code.
- Her gradient boosting results are not affected by this line. The script fails before reaching them, though, unless
  the logistic entry is changed.
- v3 does not reuse her value. `C` is chosen from the grid above by cross-validation. Her file stays as it is.

## (e) Referral rule

The rule is fitted on calibration lesions that pass every safety check in (f), with the targets stated here in
advance:

- **Shortened-interval cut-off `t1`:**
  - **Target:** 95 % melanoma sensitivity for "shortened or specialist".
  - **Rule:** the largest cut-off with at least ⌈0.95 n⌉ calibration melanomas at or above it. With n = 22, that is
    21 of 22.
- **Specialist cut-off `t2`:**
  - **Rule:** the 95th percentile of the benign calibration scores, so about 5 % of benign lesions are sent to a
    specialist.
  - If that falls below `t1`, then `t2 = t1`.
  - This is the same rule as v2 (`train_sequence.py` lines 270-271).
- **Category:** below `t1` routine monitoring; below `t2` shortened interval; otherwise specialist referral.
- **Class-conditional conformal sets:**
  - **Score:** 1 − the probability of the true outcome.
  - **Quantile:** one per outcome at α = 0.10, taken at index ⌈(n_c + 1)·0.9⌉ of the n_c calibration scores of that
    outcome. With 22 melanomas, that is the 21st of 22.
  - **Use:** a lesion gets a category only when the set holds exactly one outcome. This is the same as v2
    (`decision.conformal_outcomes`).

## (f) Safety checks in v3

**Every v2 check stays on.** A lesion that fails any of them gets no category and is referred.

**From v2, with the same limits:**

| Check | Limit |
|---|---|
| Blur | sharpness below 11.06 |
| Glare | above 0.113 |
| Unfamiliar image | not dermoscopic, or classifier-embedding distance above 15.44 |
| No lesion found | — |
| Outline missing in a used visit | — |
| Outline confidence | below 0.85; needs the 8-view outline, done for calibration and test visits and in the website |

**Changed or new for v3:**
- **Alignment quality replaces v2's `registration_uncertain`:**
  - The first-to-last alignment from the lesion-centred aligner must reach NCC ≥ 0.5 (`align_ok`). If it doesn't,
    the reason is `registration_uncertain`.
  - The 0.5 is her fixed constant (`MIN_NCC`). It is not tuned here.
  - `chg_align_ncc` stays a model input.
- **Model disagreement:** the mutual information between the 5 members, computed as in v2 (`decision.gate`).
  - The members are refitted on 5 resamples of pool C **by patient**: whole patients are drawn with replacement.
  - The limit is the 95th percentile on calibration lesions.
  - The number of test lesions this check stops is reported, alone and together with the other checks.
- **Ambiguous conformal set:** as in (e).
- **One visit:** baseline only, as now.

**Reporting without the checks:** results are also reported with the checks off, to compare with Vyshnavi's numbers,
since she applied none.

### Amendment of 23 Dec 2026: disagreement measure

**When:** after a dry run on training and calibration lesions, in which calibration labels were seen, and **before any
test lesion was read**. The dry run used one setting per model family and was not frozen.

**Problem:** with the measure above (mutual information between the 5 final scores, limit at the 95th percentile of
calibration lesions passing the image, outline and alignment checks), the limit fell below almost every melanoma. In
the dry run it stopped 110 of the 2,186 lesions reaching it, but 15 of the 16 melanomas among them. Benign lesions sit
near a risk of 0, where the members cannot disagree much in absolute terms. Fitting the conformal sets and cut-offs
on lesions passing every check would have left 1 melanoma, too few for a melanoma quantile (at least 9 needed).

**Amended rule, fixed before training:**
- **Relative measure:** mutual information divided by the entropy of the mean of the 5 final scores, the share of
  the total uncertainty that comes from the members disagreeing. Limit: 95th percentile on the same lesions. No
  other variant is tried.
- **Decision, made automatically in the full run:**
  - If the relative measure stops **8 or fewer** of the calibration melanomas reaching the check (16 in the dry run),
    it is used. The conformal sets and cut-offs are fitted on lesions that also pass it, as in (e).
  - Otherwise the original measure is kept, and the conformal sets and cut-offs are fitted on lesions passing the
    image, outline and alignment checks, before the disagreement check ("option 1").
- **Reported in the test results:** how many test lesions, and how many test melanomas, the original measure would
  have stopped, beside the counts for the measure used.
- Code: `training/v3/train.py` (step 4) and `ml_service/app/longitudinal/tabular.py` (`relative_disagreement`).

**Correction to the dry-run report:** the first table counted the 237 benign lesions stopped by disagreement over all
3,079 benign calibration lesions, including 142 that had already failed an earlier check. Among the 2,186 lesions
reaching the check, the original measure stopped 110: 15 melanomas and 95 benign.

## (g) Metrics, all on the test set, scored once

**On every test lesion with two or more visits:**
- **Ranking:** AUROC and AUPRC (with prevalence), each with a 95 % patient bootstrap (2,000 resamples, seed 0).
- **Comparisons, with paired patient-bootstrap differences:**
  - v3 against single image (`p_last`);
  - v3 against change only.

**On lesions given a category:**
- Sensitivity and specificity at `t1` and `t2`.
- The category table by label (specialist, shortened, routine, no category).
- The share of lesions given a category, and each referral reason.

**Conformal coverage on test:**
- marginal and per outcome;
- by visit count (2, 3, 4, 5+).

**Comparisons on the same lesions:**
- **v2: run on all 1,883 test lesions** (approved), through the same code as Vyshnavi's `evaluate_real.py` (the
  installed v2, every check on). Her stored v2 results for the 463 are used to check that the run reproduces them.
- **Vyshnavi's model:** `vyshnavi/results/real_model_isic_2026-12-21/test_scores.csv` for the 463 of her lesions in
  test.

**Subgroups:** each result is repeated for Vyshnavi's 463 and for the 1,420 new lesions, and also by source (UQ,
ViDIR, MSK, MEL-SELF) as counts.

**With 20 test melanomas (16 patients), the intervals will be wide.** Melanoma results are also given as counts.

## Shipping (decided 22 Dec 2026)

- **Format:** the 5 members are exported as JSON:
  - trees: threshold, feature, left, right, leaf value, which way a missing value goes;
  - for logistic regression: scaler, imputation values and coefficients.
- **Evaluator:** a numpy evaluator in the ml-service runs them, with no scikit-learn there.
- **Parity test:** the largest |numpy − scikit-learn| over every training, calibration and test row must be ≤ 1e-9,
  or training stops. A check on scikit-learn 1.5.2 boosting with missing values gave 1.1e-16.
- **Recorded:** the scikit-learn version and the file checksums.
- **Packages:** pyarrow 18.1.0 is installed in `D:\ml-venv` for training only, to read the metadata. The newest
  pyarrow was blocked by Windows Smart App Control. Nothing new goes into the ml-service.

## (h) Expected run time on this laptop (4 processes)

| Step | Size | Time |
|---|---|---|
| Image download (public ISIC bucket) | 42,315 images, about 38 GB | about 1-4 h, depending on the connection |
| Per-visit features, 1 view (0.52 s per visit measured) | about 41,000 visits | about 1.5 h |
| Alignments (0.41 s each measured) | about 58,000 | about 1.7 h |
| 8-view outline check, calibration and test only (3.6 s per visit measured) | about 17,500 visits | about 3.8 h |
| Cross-validation grids and the 5 final members | — | under 30 min |
| Calibration, freeze, test scoring once, bootstrap | — | minutes |
| v2 on all 1,883 test lesions (approved) | — | about 2.5 h |

**Total:** about 9-11 h of computing plus the download, so overnight. All 6,642 benign lesions of pool C are used
(approved).

## Order of work after approval

1. Write the manifest (pools, split and checksums) and commit it.
2. Download, then extract features (resumable, in chunks).
3. Cross-validation in pool C, then fit the final members.
4. Fit the calibration rules. Commit `frozen.json`: model, features, cut-offs, quantiles and limits.
5. Score the test set once. Commit the results and the methods note.
6. Add the v3 adapter beside v2, with the parity test. Stop before changing any default.
