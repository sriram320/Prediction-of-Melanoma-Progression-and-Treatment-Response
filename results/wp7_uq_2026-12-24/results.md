# WP7 results: false alarms on new UQ patients

Protocol: `training/wp7/PROTOCOL.md`, committed before scoring. Frozen models and cut-offs; scored once; nothing changed afterwards.

**1,126 lesions of 74 patients, none diagnosed as cancer.** This measures false alarms only. It says nothing about finding melanomas.

| Model | False alarms, all lesions | False alarms, lesions with an answer | No answer | Patients with a false alarm |
|---|---|---|---|---|
| v2 | 0.8% (9/1,126; 0.3% to 1.4%) | 15.8% (9/57; 6.7% to 26.8%) | 94.9% (1069/1,126; 93.0% to 96.6%) | 8 of 74 |
| v3 | 0.4% (4/1,126; 0.0% to 0.8%) | 0.6% (4/617; 0.0% to 1.6%) | 45.2% (509/1,126; 39.2% to 51.7%) | 3 of 74 |
| wp4b warning | 10.8% (122/1,126; 6.9% to 15.6%) | 14.1% (122/864; 9.1% to 19.9%) | 23.3% (262/1,126; 18.0% to 29.1%) | 41 of 74 |

False alarm: v2 and v3 give shortened interval or specialist referral; the wp4b warning fires. No answer: v2 and v3 give no category, which the website sends to a dermatologist; for wp4b, the photos do not line up. Intervals: 95 %, patients resampled 2,000 times.

## v2

| Lesions | False alarms | No answer |
|---|---|---|
| All lesions | 0.8% (9/1,126; 0.3% to 1.4%) | 94.9% (1069/1,126; 93.0% to 96.6%) |
| 2 visits | 2.5% (3/121; 0.0% to 5.2%) | 81.0% (98/121; 73.4% to 87.1%) |
| 3 visits | 2.3% (3/131; 0.0% to 5.1%) | 91.6% (120/131; 85.6% to 96.5%) |
| 4 or more visits | 0.3% (3/874; 0.0% to 0.8%) | 97.4% (851/874; 95.7% to 98.6%) |
| General-population patients | 0.8% (9/1,107; 0.3% to 1.5%) | 94.9% (1051/1,107; 92.8% to 96.7%) |
| High-risk patients | 0.0% (0/19; 0.0% to 0.0%) | 94.7% (18/19; 90.9% to 100.0%) |
| Judged benign by eye | 0.8% (9/1,115; 0.3% to 1.4%) | 95.0% (1059/1,115; 93.0% to 96.7%) |
| Tissue-tested, not cancer | 0.0% (0/11; 0.0% to 0.0%) | 90.9% (10/11; 70.0% to 100.0%) |

Outcomes: no category 1,069, routine 48, shortened 5, specialist 4.

Reasons for no answer (a lesion can have several): registration_uncertain 1,059, model_disagreement 190, segmentation_low_confidence 71, ambiguous_prediction 69, out_of_distribution 31.

## v3

| Lesions | False alarms | No answer |
|---|---|---|
| All lesions | 0.4% (4/1,126; 0.0% to 0.8%) | 45.2% (509/1,126; 39.2% to 51.7%) |
| 2 visits | 0.0% (0/121; 0.0% to 0.0%) | 51.2% (62/121; 40.8% to 61.9%) |
| 3 visits | 1.5% (2/131; 0.0% to 4.0%) | 51.1% (67/131; 40.8% to 62.5%) |
| 4 or more visits | 0.2% (2/874; 0.0% to 0.8%) | 43.5% (380/874; 37.7% to 50.9%) |
| General-population patients | 0.4% (4/1,107; 0.0% to 0.9%) | 45.0% (498/1,107; 39.5% to 51.9%) |
| High-risk patients | 0.0% (0/19; 0.0% to 0.0%) | 57.9% (11/19; 27.3% to 100.0%) |
| Judged benign by eye | 0.4% (4/1,115; 0.0% to 0.9%) | 44.9% (501/1,115; 38.9% to 51.4%) |
| Tissue-tested, not cancer | 0.0% (0/11; 0.0% to 0.0%) | 72.7% (8/11; 40.0% to 92.9%) |

Outcomes: routine 613, no category 509, specialist 4.

Reasons for no answer (a lesion can have several): outline_low_confidence 444, registration_uncertain 262, no_lesion_found 79, out_of_distribution 34, ambiguous_prediction 13, model_disagreement 11.

## wp4b warning

| Lesions | False alarms | No answer |
|---|---|---|
| All lesions | 10.8% (122/1,126; 6.9% to 15.6%) | 23.3% (262/1,126; 18.0% to 29.1%) |
| 2 visits | 1.7% (2/121; 0.0% to 4.3%) | 30.6% (37/121; 20.7% to 40.8%) |
| 3 visits | 5.3% (7/131; 1.6% to 9.6%) | 30.5% (40/131; 21.2% to 40.5%) |
| 4 or more visits | 12.9% (113/874; 8.3% to 18.5%) | 21.2% (185/874; 15.9% to 27.8%) |
| General-population patients | 10.9% (121/1,107; 6.8% to 15.6%) | 23.1% (256/1,107; 18.2% to 29.1%) |
| High-risk patients | 5.3% (1/19; 0.0% to 9.1%) | 31.6% (6/19; 15.4% to 62.5%) |
| Judged benign by eye | 10.9% (121/1,115; 6.8% to 15.7%) | 23.0% (256/1,115; 17.8% to 28.9%) |
| Tissue-tested, not cancer | 9.1% (1/11; 0.0% to 30.0%) | 54.5% (6/11; 20.0% to 83.3%) |

## Limits

- **Time between visits is the published plan (every six months), not real dates.** Real dates are not released.
- New patients, but not a new clinic: v3 was trained on other patients' lesions from the same university.
- Most lesions were called benign by eye and follow-up, not by a tissue test.
- Tests of false alarms only: no cancer is in this set.

Data: Ghahari et al., UQ eSpace, doi 10.48610/a13deaf; Ghahari et al., Sci Data 12, 1602 (2025), doi 10.1038/s41597-025-05880-2.
