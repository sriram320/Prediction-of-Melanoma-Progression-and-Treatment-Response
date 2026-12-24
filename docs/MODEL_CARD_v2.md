# Model card: melanotrack-longitudinal v2

**Research model. Not for clinical use.** It was trained and tested on **simulated** follow-up visits. No real patient
has been followed with it.

## What the model is

The model reads two or more dermoscopic photos of one lesion, taken at different visits:

1. A U-Net draws the outline of the lesion in each photo.
2. An EfficientNet-B3 image classifier turns each photo into a numerical description and a melanoma score.
3. The photos are aligned, and size, colour, shape and texture are measured at each visit.
4. Five small recurrent networks (GRU with attention) read all visits together. Their average is the risk score.

The risk score gives one of three categories: routine monitoring below 0.1742, shortened follow-up interval below 0.3928,
specialist referral from 0.3928. If any safety check fails, there is no category and the case goes to a clinician.

Version 2 retrains step 4 on a split that keeps all photos of one lesion or patient together. The outline model and the
image classifier are unchanged from version 0.1.0.

## What it predicts: simulated progression, not a diagnosis

A lesion counts as "progressed" if it is a melanoma, **or** if the simulator gave it uneven growth with colour change. The
diagnoses are real; the change over time is simulated. A high score does not mean melanoma, and a low score does not rule
it out.

## Training data

- **Source:** public dermoscopic images from the ISIC archive (ISIC 2017, 2019 and 2020). No hospital or patient data.
- **Follow-up:** we did not have real repeat visits to train on. Each real photo is the latest visit,
  and a simulator generates the earlier visits from it, with changes in camera position, light, blur and noise.
- **Split of the sequence model (lesions):** 860 training, 329 validation, 358 calibration, 416 test. Four were excluded.

### Licence and use

The image classifier and outline model were trained on images from the ISIC archive. All model files are shared for research use only. They are not a medical device and must not be used for clinical decisions. Check the licence of each ISIC dataset before any other use.

## Results

All values in this section come from `results/paper_v2_2026-12-13/results.json`. They describe 415 test lesions with
simulated follow-up, 157 of them progressed. One of the 416 test lesions was not scored, because fewer than two of its
visits had an outline.

| | Sequence model | Single visit | Growth rule |
|---|---|---|---|
| AUROC (95 % interval) | 0.960 (0.941–0.977) | 0.684 (0.628–0.736) | 0.743 (0.685–0.800) |
| AUPRC | 0.951 | 0.585 | – |
| Brier score | 0.073 | 0.216 | – |
| Calibration error | 0.038 | 0.054 | – |
| Sensitivity | 0.866 | 0.318 | – |
| Specificity | 0.915 | 0.876 | – |

Sensitivity and specificity use the cut-off 0.3928 for the sequence model and 0.4093 for the single visit.

**Conformal coverage** (target 0.90, accepted from 0.88): 0.904 per lesion, met; 0.879 per visit, **missed**. It is lowest
at the second visit (0.822).

**Categories with all safety checks on:**

| Lesion type (simulated) | Lesions | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|---|
| Melanoma, changing | 61 | 32 | 0 | 0 | 29 |
| Melanoma, no visible change | 17 | 2 | 2 | 4 | 9 |
| Benign, suspicious change | 79 | 44 | 1 | 0 | 34 |
| Benign, no suspicious change | 258 | 7 | 8 | 155 | 88 |
| All | 415 | 85 | 11 | 159 | 160 |

## Safety checks

Each of these withholds the category and refers the case to a clinician:

| Check | Limit |
|---|---|
| The result is ambiguous: the conformal set does not hold exactly one outcome | quantiles 0.2978 (stable), 0.8088 (progressed) |
| The five networks disagree | above 0.1784 |
| The lesion outline is uncertain | confidence below 0.85 |
| No outline was found | – |
| Photo is blurred or has glare | in `sequence.json` |
| Photo is unlike the training images, or is not dermoscopic | in `classifier.json` |
| The visits could not be aligned | in `ml_service/app/longitudinal/register.py` |
| The model fails, or its files are missing | – |

A single visit is stored as a baseline without a score.

## The website compared with the paper evaluation

The values above come from the evaluation code. The website runs the same model on the same photos but handles them slightly
differently. On the 415 test lesions it gives the **same category for 394 (94.9 %)**. These figures come from the parity
test (`training/sequence/paper_v2/parity/`), not from `results.json`.

| Difference | Paper evaluation | Website | Effect on the 415 lesions |
|---|---|---|---|
| Lesion outline | 1 view | 8 views | risk moves by more than 0.0001 in 329 |
| Photo the others are aligned to | first simulated visit, even if unused | first visit it has | risk moves by more than 0.0001 in 96 |
| Time between visits | exact | whole days | risk moves by more than 0.0001 in 71 |
| Unfamiliar-image check | 2 views | 8 views | verdict changes in 5 |
| Risk score | full precision | 4 decimals | at most 0.00005 |

A lesion can be counted in more than one row. Of the 21 lesions with another category:

- 7 get a category that the paper evaluation withheld. All 7 are benign.
- 9 lose their category.
- 5 move between categories. One is a melanoma without visible change (`ISIC_0015189`), from shortened interval to routine.

On the website 5 of 17 melanomas without visible change are therefore marked routine, against 4 of 17 in the paper
evaluation. No changing melanoma is marked routine in either.

## Known limits

- **Simulated follow-up.** The results show how well the model recognises the changes our simulator draws. They do not
  estimate performance on patients.
- **Melanomas that do not change visibly** are the weak point: 4 of 17 were marked routine.
- **Many cases get no category:** 160 of 415.
- **The test set was not untouched.** Version 0.1.0 was scored on the same lesions before version 2 was built. The choices
  for version 2 were frozen before its own test run.
- **Some overlap with the image models.** They were trained or selected with photos of the same lesion or patient for 10 of
  the 415 test lesions. Without those 10 the AUROC is 0.959.
- **Highlight maps** explain the image classifier on one photo, not the risk score, and can fall outside the lesion.
- **Skin tone, age and body site** were not evaluated for the sequence model.
- **Dermoscopic photos only.** Phone photos are always referred.
- **Treatment response** is not predicted.

## Why the model gave its score
Beside each result with a category, the website says which visit and which measured changes moved the score most. Every sentence is a fixed text with
the score of a real rerun of this model (`ml_service/app/longitudinal/why.py`): one visit left out, or one property set back to its value at the first
visit. The effects do not add up, and they explain the model, not the lesion. A withheld result shows no score, so its reasons are shown instead,
with the visits that raised them.
