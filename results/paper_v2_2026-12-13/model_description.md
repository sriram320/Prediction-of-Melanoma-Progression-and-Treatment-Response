# Model description, paper version 2

Written for: the methods section of the paper. Citations give the file and line on branch `p6-paper-v2` (commit `425909e`). Paths are relative to the repository root. Items not found in the code are marked NOT FOUND.

## Inputs per visit

Each visit gives a 149-value token (`ml_service/app/longitudinal/tokens.py:18`). It holds a 32-value projection of the 256-value image embedding (`tokens.py:17`); the image classifier's melanoma logit (`tokens.py:48-52`); 29 lesion measurements in six groups (`ml_service/app/longitudinal/features.py:120-128`); their change since the previous visit and since the baseline; the change per month; the embedding distance to the baseline and to the previous visit; and two time encodings. Sizes enter as log-ratios, so no millimetre scale is needed. The model uses the baseline and the five most recent visits (`tokens.py:16, :44-45`). Training used at most five visits (`training/sequence/train_sequence.py:36`), so six-visit inputs at serving time were not seen in training. No test lesion has more than five visits.

## Architecture, training and ensemble

Each token is projected to 128 values (linear, layer norm, GELU, dropout 0.3; `train_sequence.py:91`). A one-layer GRU with 128 units (`:92`) feeds attention pooling (`:93, :97-104`) and two linear heads, for risk and change (`:95`). Each member has 135,426 parameters, computed from these layer sizes (NOT stored in the code); five members have 677,130.

The loss is focal loss with gamma 2 on risk, plus 0.5 times a binary cross-entropy on change (`:107-109, :130`). Training uses AdamW, learning rate 1e-3, weight decay 0.01 (`:117`), batches of 64 (`:128`) and gradient clipping at 1.0 (`:133`). No learning-rate schedule was used (NOT FOUND). Each epoch draws new simulated follow-ups (`:113, :121`). Training runs up to 80 epochs (`:112, :232`) and stops after 12 epochs without gain in validation AUPRC (`:112, :138-144`). For 30 % of lesions per batch, the image embedding is zeroed (`:123-124`).

Five members use seeds 0 to 4 (`train_sequence.py:34, :255`; `torch.manual_seed(seed)` at `:114`). Their probabilities are averaged after one temperature is fitted on validation data (`:165-171, :267`). The referral risk is that average (`ml_service/app/longitudinal/decision.py:40`).

## Simulated follow-up

Each ISIC image is the latest of five visits. The four earlier visits are generated from it backwards in time, spaced 2.5 to 9 months apart (`training/sequence/build_sequences.py:3-5, :33, :46, :57-64`). A melanoma progresses with probability 0.70, and a benign lesion with probability 0.25 (`train_sequence.py:33, :58`). A progressing lesion grows by a factor of 1.3 to 2.0 over 18 months, with asymmetry 0.2 to 0.8 and colour change 0.3 to 0.9 (`build_sequences.py:49-50`). Of the non-progressing benign lesions, 25 % grow by a factor of 1.05 to 1.25 (`:51-52`). Other visits vary by a normal 3 % in area (`:64`). Each visit is rendered with rotation ±30°, scale exp(±0.12) and shift ±16 pixels at 256 pixels (`:69`; `training/melanotrack_ml/src/simulate.py:158-160`). Colour gain varies by ±10 %, gamma by ±15 %, offset by ±0.04, and blur by up to 1 pixel (`simulate.py:144-156`). Each scenario keeps a random subset of two or more visits, and lesions with fewer than two measurable visits are not scored (`train_sequence.py:57-66`). Seeds start from 0 (`training/sequence/common.py:12`).

## Grouped split

Two images are linked if they share at least 15 SIFT points after registration, or a lesion or patient identifier in the ISIC archive, or were already in one near-duplicate group (`training/sequence/paper_v2/grouping.py:1-28, :39, :213-232`). The 430 ISIC 2017 test images stay the test set. Groups that cross partitions are moved whole (`grouping.py:247`). Sizes are 860 train, 329 validation, 358 calibration and 416 test lesions, with 4 excluded (`results/paper_v2_2026-12-13/results.json`, `grouping.sizes_v2`). The split file is `training/sequence/paper_v2/split_grouped.csv`, SHA-256 `41380ce5...bb85dbbb5`.

## Referral rule and safety checks

The risk is below t1 = 0.1742 (routine), below t2 = 0.3928 (shortened interval), or otherwise specialist referral (`decision.py:48-49`). The cut-offs are set on validation lesions (`train_sequence.py:270-271`) and frozen in `training/sequence/paper_v2/frozen.json`. Any check below gives no category and a referral (`decision.py:43-47`):

| Check | Threshold | Where |
|---|---|---|
| Conformal set not a single outcome | set size not 1 | `decision.py:42, :44-45` |
| Member disagreement | above 0.1784 (98th percentile, calibration) | `decision.py:46-47`; `train_sequence.py:285` |
| Blur | sharpness below 11.06 (1st percentile, training) | `ml_service/app/adapters/longitudinal.py:70-73`; `train_sequence.py:215-225` |
| Glare | above 0.113 (99th percentile) | same |
| Out of distribution | distance above 15.44, or not dermoscopic | `longitudinal.py:79-82`; `classifier.json` |
| No lesion found | fewer than 30 outline pixels | `longitudinal.py:84` |
| Registration failed | scale outside 0.5–2.0, or shift above 256 pixels | `longitudinal.py:136-137`; `ml_service/app/longitudinal/register.py:25-30` |
| Outline missing in a visit | no outline | `longitudinal.py:138-141` |
| Outline confidence | eight-view agreement below 0.85 | `backend/app/core/config.py:54`; `backend/app/services/inference.py:133-135`; `training/sequence/build_sequences.py:82` |

## Conformal method

The method is split-conformal prediction for 90 % coverage (`train_sequence.py:35, :280`), with score one minus the probability of the true outcome, fitted on calibration lesions. Version 0.1.0 uses one quantile for both outcomes (marginal), 0.3554 (`q_hat` in its `sequence.json`). The marginal quantile of version 2 is 0.3851 (`frozen.json`); it was computed for comparison and the website does not use it. For paper version 2, the chosen variant is class-conditional, with one quantile per true outcome: 0.2978 for stable and 0.8088 for progressed lesions (`frozen.json`). It was chosen by 20 repetitions of 5-fold cross-validation within the calibration lesions, keeping groups together. The variant whose worse-covered class had the higher coverage was used (`training/sequence/paper_v2/choose.py:29, :51-63, :96`; `training/sequence/paper_v2/lib.py:108-115`). On the website, version 2 uses this class-conditional gate and version 0.1.0 keeps its single quantile (`conformal_outcomes` in `decision.py`, branch `p7-v2-default`).

## Single-visit comparison

The single-visit model is a logistic calibration of the image classifier's melanoma logit on the latest visit (`training/sequence/paper_v2/choose.py:42-46`). Its main cut-off, 0.4093, is the 95th percentile of validation lesions that did not progress. The second cut-off, 0.1897, is the 5th percentile of those that did (`choose.py:48`). Both are frozen in commit `49aa790`.

Two notes. The `test` entry in the v2 model's saved `sequence.json` holds calibration lesions under `DEV_` identifiers, not the test set (`choose.py:33-38`). The image-quality limits and out-of-distribution threshold are those of version 0.1.0, not recomputed on the grouped split.
