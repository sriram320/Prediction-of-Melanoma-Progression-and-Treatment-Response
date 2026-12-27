# Model v3: test results (real ISIC follow-up, scored once on 23 Dec 2026)

Model: v3 (frozen 2026-12-23T19:02:13, protocol commit 8544777). Methods: `methods.md`. Per-lesion scores: `test_scores.csv`. Intervals: 2000 patient resamples, seed 0, 2.5 and 97.5 percentiles.

## Test set

- 1,883 lesions from 138 patients; 20 melanomas (16 patients), all among Vyshnavi's 634 held-out lesions and **scored before** by her model and by v2.
- 1,420 lesions never scored before, **all benign** (0 melanomas): they add to specificity only.
- 1,880 lesions scored (20 melanomas); 3 have fewer than two visits with a lesion found and are referred.

## Ranking (every scored lesion, checks off)

| Score | AUROC (95 % CI) | AUPRC (95 % CI) |
|---|---|---|
| v3 (stage 2) | 0.897 (0.781–0.977) | 0.354 (0.065–0.605) |
| stage 1 alone (no classifier input) | 0.870 (0.755–0.941) | 0.209 (0.043–0.409) |
| single image (p_last) | 0.872 (0.728–0.964) | 0.198 (0.047–0.395) |
| change only | 0.855 (0.747–0.923) | 0.092 (0.024–0.248) |

Prevalence 0.011 (20 of 1,880).

**Main comparison, v3 minus the single image (paired):** +0.025 (-0.011 to +0.066). **Follow-up was not shown to add anything over the latest image.**

- v3 minus change only: +0.043 (-0.061 to +0.160).
- v3 minus stage 1 alone: +0.028 (-0.060 to +0.109).

**Vyshnavi's model on her 463 lesions in test (20 melanomas):** hers 0.876 (0.746–0.960), v3 0.886 (0.762–0.970); difference +0.010 (-0.063 to +0.073).

**v2 on the same lesions (1,853 with a v2 risk, 19 melanomas):** v2 0.797 (0.679–0.888), v3 0.897 (0.771–0.980); difference +0.100 (-0.020 to +0.228).

## Categories with every check on (all test lesions)

| | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|
| Melanoma (20) | 9 | 0 | 3 | 8 |
| Benign (1,863) | 31 | 2 | 1,128 | 702 |

- **12 of 20 melanomas get a category; 3 are marked routine monitoring.** The others are referred.
- Share of lesions given a category: 62.3%.
- At t1 = 0.01005, among lesions given a category: sensitivity 0.750 (9 of 12), specificity 0.972 (1,128 of 1,161).
- At t2 = 0.01067, among lesions given a category: sensitivity 0.750 (9 of 12), specificity 0.973 (1,130 of 1,161).

**v2, every check on, same lesions:**

| | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|
| Melanoma (20) | 2 | 0 | 0 | 18 |
| Benign (1,863) | 9 | 3 | 130 | 1,721 |

Share given a category: 7.6%.

## Referral reasons (a lesion can have several)

| Reason | Lesions | Melanomas | Only reason |
|---|---|---|---|
| outline_low_confidence | 485 | 1 | 227 |
| registration_uncertain | 216 | 2 | 27 |
| low_image_quality | 175 | 3 | 45 |
| ambiguous_prediction | 103 | 2 | 39 |
| model_disagreement | 91 | 3 | 68 |
| no_lesion_found | 34 | 1 | 0 |
| out_of_distribution | 10 | 0 | 4 |

**Disagreement check** (relative measure, amendment of 23 Dec 2026), on the 1,280 lesions reaching it (16 melanomas): stopped 68 (3 melanomas). **The original measure would have stopped 36 (11 melanomas).**

## Checks off (every scored lesion)

| | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|
| Melanoma (20) | 15 | 0 | 5 | 0 |
| Benign (1,860) | 156 | 7 | 1,697 | 0 |

- At t1: sensitivity 0.750 (15 of 20), specificity 0.912 (1,697 of 1,860).

- At t2: sensitivity 0.750 (15 of 20), specificity 0.916 (1,704 of 1,860).

## Conformal coverage (target 0.90; 1,212 lesions reaching the conformal step)

- Marginal 0.938; benign 0.941 (n 1,199); melanoma 0.692 (n 13).
- By visits: 2: 0.885 (n 410); 3: 0.918 (n 294); 4: 0.996 (n 232); 5+: 0.989 (n 276).
- Sets with a single outcome: 96.8%.

## Subgroups

**Vyshnavi's 463 (scored before):** 463 lesions, 20 melanomas; given a category 59.8%; benign below t1 among those given a category 0.985, checks off 0.887. v3 AUROC 0.886 (0.762–0.970).

| | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|
| Melanoma (20) | 9 | 0 | 3 | 8 |
| Benign (443) | 4 | 0 | 261 | 178 |

**new 1,420 (all benign):** 1,420 lesions, 0 melanomas; given a category 63.1%; benign below t1 among those given a category 0.968, checks off 0.920.

| | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|
| Melanoma (0) | 0 | 0 | 0 | 0 |
| Benign (1,420) | 27 | 2 | 867 | 524 |

**By source:**

| Source | Lesions | Melanomas | Specialist | Shortened | Routine | No category |
|---|---|---|---|---|---|---|
| MEL-SELF | 181 | 3 | 1 | 0 | 0 | 180 |
| MSK | 41 | 11 | 13 | 0 | 18 | 10 |
| UQ | 1,415 | 3 | 3 | 0 | 946 | 466 |
| ViDIR | 246 | 3 | 23 | 2 | 167 | 54 |

**v2 reproduction:** on 463 of Vyshnavi's lesions, the same risk for 368, the same category for 458 and the same reasons for 457 (risk compared at 4 decimals). The rerun, not her stored rows, is used for every v2 figure above. The cause of the differences was not found: see the methods note. First 50 differing lesions: IL_6719962, IL_2171879, IL_2931518, IL_2266913, IL_9538590, IL_1962864, IL_4657752, IL_0628104, IL_4532775, IL_4776926, IL_4783940, IL_8006149, IL_8160631, IL_9613534, IL_0252853, IL_3787722, IL_4716150, IL_6091865, IL_8445578, IL_0279066, IL_0347783, IL_0925189, IL_1835713, IL_3970096, IL_4166228, IL_4319399, IL_6267483, IL_6677817, IL_6868414, IL_8021526, IL_8334680, IL_9187136, IL_9405871, IL_8947264, IL_9802174, IL_5598881, IL_4963242, IL_6351365, IL_3700564, IL_5935509, IL_6271423, IL_9176772, IL_4490547, IL_7510070, IL_9502827, IL_6263022, IL_7437269, IL_0426295, IL_7144301, IL_3902402.

## Limits

- 20 test melanomas from 16 patients, all scored before by Vyshnavi's model and by v2: every interval is wide.
- The 1,420 new test lesions are all benign; a cleaner test set needs new data (for example the UQ dataset).
- The image classifier trained on images of the training patients (pool C); rule R2 keeps its probability out of stage 1.
- The disagreement measure was amended after calibration labels were seen, before any test lesion was read.
