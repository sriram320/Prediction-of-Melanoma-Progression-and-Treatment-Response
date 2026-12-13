# MelanoTrack results for the paper

MelanoTrack sequence model 0.1.0 on SIMULATED follow-up of public ISIC images. Not clinical performance. Not the Week 14 gradient-boosted model, whose code is not in this repository.

- Created 2026-12-13T18:10:13+05:30 with code at commit `31106dd5435044edaaec47b2ef5e4c3ccd2ea225`
- Command: `D:/ml-venv/Scripts/python training/sequence/evaluate_paper.py`
- Compared with the audit and the saved model: 45 checks, 0 differences
- Full-precision values are in `results.json`. Printed metrics have 3 decimals.

## a, b. Sequence model and single-visit model (415 test lesions, 157 progressed)

| Metric | Sequence model | Single visit |
|---|---|---|
| AUROC | 0.961 | 0.684 |
| AUPRC | 0.950 | 0.585 |
| Brier score | 0.076 | 0.217 |
| Calibration error (ECE, 10 bins) | 0.050 | 0.060 |
| Sensitivity | 0.854 | 0.287 |
| Specificity | 0.919 | 0.903 |
| Precision | 0.865 | 0.643 |
| F1 | 0.859 | 0.396 |
| Cut-off | 0.5108 | 0.4035 |
| TP / FN / FP / TN | 134 / 23 / 21 / 237 | 45 / 112 / 25 / 233 |

All 415 lesions are scored here, including those the safety checks would refer without a category.

**Single-visit cut-off:** This model has no referral cut-off of its own. Its score was calibrated on validation lesions and the cut-off set with the same 95 % validation rule as t2. The rule was chosen AFTER THE FACT; the paper must say so. Set at `training/sequence/evaluate_paper.py:140`.

## c, d, e. Other values

| Value | Result | Based on |
|---|---|---|
| Growth rule AUROC | 0.743 | 415 lesions |
| Conformal coverage (target 0.90) | 0.848 | 415 lesions, one prediction each |
| Sequence model AUROC, 95 % CI | 0.942 to 0.977 | 2,000 bootstrap samples |

## f. Safety checks

**The paper uses the first table (all checks).**

With the photo and alignment checks (25.5 % without a category, 106 of 415):

| Lesions | Total | Specialist | Shortened interval | Routine | No category |
|---|---|---|---|---|---|
| Melanoma, changing | 61 | 45 | 0 | 0 | 16 |
| Melanoma, no visible change | 17 | 2 | 2 | 6 | 7 |
| Benign, suspicious change | 79 | 58 | 2 | 1 | 18 |
| Benign, no suspicious change | 258 | 9 | 7 | 177 | 65 |
| All lesions | 415 | 114 | 11 | 184 | 106 |

With the model's own uncertainty checks only (10.1 % without a category, 42 of 415):

| Lesions | Total | Specialist | Shortened interval | Routine | No category |
|---|---|---|---|---|---|
| Melanoma, changing | 61 | 57 | 0 | 0 | 4 |
| Melanoma, no visible change | 17 | 2 | 2 | 10 | 3 |
| Benign, suspicious change | 79 | 68 | 2 | 2 | 7 |
| Benign, no suspicious change | 258 | 11 | 10 | 209 | 28 |
| All lesions | 415 | 138 | 14 | 221 | 42 |

model_only = conformal set + ensemble disagreement. all_checks adds glare, blur, unfamiliar image and failed alignment. The website also refers weak outlines (confidence below 0.85); that confidence was not stored for the simulated visits, so it is not counted here.

Non-skin pictures: 39 of 39 referred (39 without the outline-confidence check).

## g. Automated tests

88 passed: 24 in `ml_service`, 64 in `backend`; 0 failed, 0 skipped.

## Checks

- All 415 lesions come from the test split: yes. 430 images were chosen, 416 had a usable outline and 415 had at least two measured visits.
- Lesions shared with training / validation / calibration: 0 / 0 / 0 (by image id and by near-duplicate or patient group).
- Shared with the ISIC 2017 images that trained the outline and image models: 0.
- The 415 images form 414 distinct near-duplicate groups.
- The referral cut-off was chosen on **validation** data (329 lesions, 4 simulated follow-ups each) at `training/sequence/train_sequence.py:271`.

## Seeds

Base 0 (`training/sequence/common.py:12`); networks 0-4 (`training/sequence/train_sequence.py:114`); bootstrap 0, 2,000 samples (`training/sequence/train_sequence.py:178`).

## Environment

- **All metrics:** `D:/ml-venv`, Python 3.11.9, numpy 2.2.6, scipy 1.14.1, scikit-learn 1.5.2, scikit-image 0.24.0, shap not installed, pandas 2.2.3, torch 2.15.0+cpu, onnxruntime 1.20.1, opencv-python-headless 4.10.0.84; Windows-10-10.0.26300-SP0. No metric comes from another environment.
- **Test count only:** `backend/.venv`, Python 3.11.9, NumPy 2.1.3. The tests need the website's packages.
- **Working tree:** clean, with one listed exception: 5 personal documents kept on the laptop only: the folder 'Phase 1 Eval Document/' (4 files) and 'Week_11_Major_Project.pdf'. They contain student numbers, and some contain email addresses. No code uses them.

## Limitations

- Follow-up visits are simulated; only the latest photo of each lesion is real.
- ISIC 2017 has no lesion or patient ids. Overlap is checked by image id and near-duplicate group; overlap of patients cannot be ruled out.
- The image models also trained on ISIC 2018-2020. Copies of ISIC 2017 images were removed from those sets when they were trained (notebooks 01 and 02); that removal was not checked again here.
- The 415 test images form 414 near-duplicate groups. The bootstrap resamples images, so the interval may be slightly narrow.
- The model's own test scores were already known when the single-visit cut-off rule was chosen.
