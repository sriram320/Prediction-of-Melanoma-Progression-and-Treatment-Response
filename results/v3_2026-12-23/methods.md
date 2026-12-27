# Model v3: methods of the test run (23 Dec 2026)

Protocol: `training/v3/PROTOCOL.md` (approved 22 Dec 2026, amended 23 Dec 2026). Frozen choices:
`training/v3/frozen.json` (commit `22a4795`). Results: `results.json`, `results.md` and the per-lesion
`test_scores.csv` in this folder. Follow-up visits are **real**, from the public ISIC archive; nothing here is
simulated.

## Data

- **Serial lesions:** 11,682 lesions with dermoscopic images on two or more days, from 1,135 patients (42,315 images,
  ISIC metadata snapshot of 10 Dec 2026, SHA-256 `faee5ce2…9134`). Labels as in Vyshnavi's work: melanoma (in situ,
  invasive or not specified, not "atypical") against benign; 82 melanomas.
- **Licences:** CC-BY, CC-BY-NC and CC-0 per image; attribution and licence of each image are in the manifest
  (`training/data/v3/images.csv`, not in git). Research use only.
- **One image per lesion and day** for v3 (the smallest ISIC ID), decoded with PIL's JPEG draft mode at 1,500 px.

## Split by patient and leakage

| Set | Patients | Lesions | Melanomas | Use |
|---|---|---|---|---|
| Training (pool C) | 600 | 6,682 | 40 | stage 1: model choice by cross-validation, final members |
| Calibration (pool B + one third of pool A) | 397 | 3,117 | 22 | stage 2, disagreement limit, conformal sets, cut-offs |
| Test (two thirds of pool A) | 138 | 1,883 | 20 | scored once |

- **Pool C** patients have at least one image the image classifier trained on, so the classifier's probability is
  in-sample there. Rule R2 keeps it out of stage 1 (below).
- **Test:** all 20 test melanomas (16 patients) are among Vyshnavi's 634 held-out lesions and were scored before, by
  her model and by v2. The other 1,420 test lesions had never been scored, and all are benign.
- **Image-ID check before scoring (23 Dec 2026):** none of the 6,927 test images used by v3, and none of the 11,204
  calibration images, has an ID in the outline model's or the classifier's ISIC 2017 / 2018 Task 1 range or in the
  ISIC 2019 training table. No test image is in the ISIC 2020 training table. 2,091 calibration images are in it,
  all in the classifier's validation (1,149) or internal-test (942) folds by its patient-group rule, so none was
  trained on. Caveat: the classifier merged near-duplicate images into groups before assigning folds; that list
  (`index.csv`, on Google Drive) was not checked, so a merge moving a calibration image into a training fold cannot
  be ruled out. It cannot affect the test set.

## Model (rule R2)

- **Per visit:** the v2 image models with one view (Vyshnavi's `extract.py`, imported unchanged) and her
  lesion-centred aligner. **Lesion features:** her `lesion_features`, also imported unchanged; a lesion needs two or
  more visits with a lesion found to be scored.
- **Stage 1:** the 34 features that do not use the image classifier. Three families (L2 logistic regression,
  gradient boosting, random forest, balanced class weights, scikit-learn 1.5.2) over a fixed grid of 43 settings,
  chosen by 3 × 5 patient-grouped cross-validation in pool C (AUROC of pooled out-of-fold scores, mean of 3 repeats).
  Best per family: random forest 0.880, boosting 0.874, logistic 0.842; the forest was more than the 0.005 tie-break
  ahead and was chosen (max depth 6, at least 20 lesions per leaf, 30 % of features per split, 300 trees). Refitted
  as 5 members on patient-bootstrap resamples of pool C.
- **Stage 2:** L2 logistic regression (C = 1.0, no class weights) on standardised logit(p_last), logit(p_max) and
  the logit of the mean stage-1 probability, fitted on calibration patients. Out-of-fold scores (5 patient folds,
  scaling fitted inside each fold) set the rules below; the final stage 2 is refitted on all 3,101 scored
  calibration lesions. **Risk** is stage 2 on the mean stage-1 probability.
- **Shipping:** the members and stage 2 are exported as JSON and scored with numpy
  (`ml_service/app/longitudinal/tabular.py`). The numpy scores matched scikit-learn to 4.8e-15 on every training,
  calibration and test row (limit 1e-9).

## Safety checks and rules

- **Checks on every visit,** with v2's limits: blur (sharpness < 11.06), glare (> 0.113), unfamiliar image (8-view
  embedding distance > 15.44), no lesion found, outline confidence < 0.85 (8-view outline), and first-to-last
  alignment below NCC 0.5 (Vyshnavi's fixed `MIN_NCC`). A lesion failing any check gets no category and is referred.
- **Model disagreement (amended 23 Dec 2026, before any test lesion was read):** the 5 stage-1 members each go through
  the fixed stage 2. The protocol's measure, mutual information between these 5 final scores, put its limit (95th
  percentile on calibration lesions passing the checks above) below 15 of the 16 calibration melanomas reaching it,
  leaving 1 melanoma to fit the rules on. The amendment, fixed in advance, used the relative measure (mutual
  information / entropy of the mean final score) if it stopped 8 or fewer of them. It stopped 1, so it is used; limit
  0.0813. The original measure is still computed and reported.
- **Conformal sets:** class-conditional, alpha 0.10, fitted on 2,076 calibration lesions passing every check before
  them (15 melanomas, 2,061 benign). A lesion gets a category only when its set holds exactly one outcome.
- **Cut-offs** on the same lesions: t1 = 0.01005 (15 of 15 calibration melanomas at or above), t2 = 0.01067 (95th
  percentile of benign scores). Below t1 routine monitoring, below t2 shortened interval, otherwise specialist
  referral. Because t1 and t2 are so close, the shortened interval is almost never given.

## The test run

- **Once:** the 1,883 test lesions were read and scored once, at 19:35 on 23 Dec 2026 (`training/v3/score_test.py`,
  committed in `e67d0fe` before the run; metrics script committed in `0bc40eb` before any metric was computed).
  No frozen choice was changed afterwards.
- **"Change only" comparator:** the protocol lists it but `train.py` did not fit it. It was fitted by the scoring
  script, on pool C with the same grid, cross-validation and tie-break, on the 22 change features, before the test
  lesions were read (gradient boosting, cross-validation AUROC 0.866).
- **Test-row parity:** the 5 members were refitted with scikit-learn (same setting, resamples and seeds) and compared
  with the frozen JSON members on the test rows: largest difference 4.6e-15.
- **v2:** the installed v2 with every check on, through Vyshnavi's `evaluate_real.py` (imported unchanged,
  `training/v3/run_v2_test.py`): every dermoscopic image of each test lesion (7,176 images), JPEG draft decoding at
  1,500 px, full sequences only. pydantic 2.14.1 was installed in the training environment (`D:\ml-venv`) for this
  run, with the user's approval; nothing changed in the ml-service or the backend. All 1,883 lesions ran with no errors (1,788 in this run, after 95 saved by a first run that was stopped and resumed with 8 worker processes instead of 6; each lesion is scored on its own, so the restart cannot change a result). Reproduction check against her stored v2 rows for the 463 of her lesions (last visit, risk at 4 decimals): the same risk for 368, the same category for 458, the same reasons for 457; 96 lesions differ in at least one. The risk differences are mostly small (median 0.0009 among the 95 with a different risk, largest 0.236), and 5 lesions change category (between routine monitoring and no category). The cause was not found: both runs used one thread per worker and 1,500 px draft decoding, the differing lesions are not the ones with several photos on one day (7 of 96, against 46 of 367 matching), and her library versions were not recorded. The size is similar to the change she reported between draft and full-size decoding (mean 0.005, largest 0.07), so a different image-decoding library is the likely cause, but this is unverified. Every v2 figure in the results uses this rerun, not her stored rows, so v2 and v3 are compared on images decoded the same way.
- **Vyshnavi's model:** her stored scores (`vyshnavi/results/real_model_isic_2026-12-21/test_scores.csv`) for the
  463 of her lesions in the test set.
- **Metrics:** AUROC and AUPRC on every scored test lesion with the checks off; the category table, the share given a
  category, referral reasons and conformal coverage with every check on. 95 % intervals from 2,000 patient
  bootstrap resamples (seed 0); paired differences use the same resamples. AUROC counts ties as one half.

## Decisions the protocol left open (fixed before the test run, in `frozen.json`)

- The checks apply to every visit, since v3 uses every visit for its features.
- Stage 2 is fitted on all scored calibration lesions; the checks select lesions for the rules, not for stage 2.
- Stage 2 has no class weights, so its output is a calibrated probability.
- Logits are clipped at 1e-6.
- The order of the rules: disagreement limit on lesions passing the image, outline and alignment checks; conformal
  sets and cut-offs on those also passing the disagreement check. The conformal set itself does not select lesions.

## Corrections and things to state in the paper

- **Dry run:** the amendment was made after a dry run on training and calibration lesions in which calibration labels
  were seen. No test lesion had been read.
- **A counting error in the dry-run report** (237 benign lesions "stopped" by the disagreement check) counted
  lesions that had already failed an earlier check. Among lesions reaching the check it stopped 95 benign lesions and
  15 melanomas.
- **Calibration patients overlap Vyshnavi's test patients:** 171 of her 634 lesions (14 melanomas) are in calibration
  by the approved split T3. They set cut-offs and conformal sets, not the model.
- **20 test melanomas from 16 patients:** every interval is wide. Melanoma results are also given as counts.
