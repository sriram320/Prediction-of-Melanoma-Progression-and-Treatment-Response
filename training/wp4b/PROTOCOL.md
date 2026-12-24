# WP4b protocol: one change warning that allows for time, visits and measurement noise (objective O4)

Written 24 Dec 2026 on branch `wp4b-flags`, **after the diagnosis on pool C and before any warning was built**. The website, `main`, the
models and WP4's results stay unchanged. **The v3 test lesions are never read**; the code refuses that split.

## Why the WP4 warnings failed (pool C only: 6,648 lesions, 40 melanomas; `results/wp4b_2026-12-24/diagnosis_pool_c.txt`)
On calibration, WP4 flagged 19.1 % of benign lesions and 18.2 % of melanomas.
1. **Mostly noise.** In benign lesions the first-to-last difference is no larger than the difference between neighbouring visits. For size,
   asymmetry and border, about all of a one-year difference is measurement noise.
2. **The wrong signals.** WP4's six measures barely separate melanoma from benign (AUROC 0.50 to 0.61; blue-grey is almost always zero). Light-dark
   variation inside the lesion (0.75) and the change of its pattern after alignment (0.72) do better. Within the source with most melanomas (MSK)
   they reach only 0.64 and 0.63, so part of the difference comes from the source.
3. **Visits.** 80 % of melanomas have exactly two visits against 36 % of benign lesions, and no pool C melanoma has four or more. Six separate
   warnings, each at 5 %, add up to a high false-alarm rate.

## Data
- **Build: pool C only.** Lesions with two or more visits in which the lesion was measured. v3's saved measurements; nothing is measured again.
- **Check: the calibration lesions, once.** They were **used before**: to fit v3's stage 2, checks and cut-offs, to check WP4's warnings, and for WP2's
  explanations. **This is not a new independent test.**
- The image classifier's outputs are not used: it was trained on pool C images, so they would look better there than they are.

## Inputs: change per year in units of its own noise
Twelve measures: size (log diameter as a share of the photo), asymmetry, radial variation, compactness, solidity, number of colours, colour
variation, colour difference from the skin, light-dark variation (`L_std`), contrast, texture entropy, dark share. Blue-grey is left out because it is
almost always zero.
- **Noise and drift per measure**, from neighbouring visits of benign lesions: variance of a difference = 2 x noise + drift x years (least squares;
  differences capped at their 99th percentile; noise at least 1 % of the mean squared difference, drift at least 0).
- **Trend:** the straight-line slope over all visits of the lesion, per year. **z = slope / its standard deviation if only noise and drift were
  present**, given the number and dates of the visits. Limited to -5 to 5. More visits make the slope more certain and do not add extra chances
  for an alarm.
- **Pattern:** log of the pattern difference between the first and last visit after lesion-centred alignment, minus its expected value in benign lesions
  for that time gap (straight line in log years), divided by the spread. Limited to -5 to 5. Only this one pair is used.
- **Photos that do not line up** (v3's check, first to last) cannot be judged: no warning. They stay in every denominator as "not flagged".

## Candidates (fixed now)
- **A:** z of light-dark variation.
- **B:** mean of A and the pattern score.
- **C:** L2 logistic regression on all 13 scores (standardised, C = 0.01, balanced class weights).

A and B were chosen from the diagnosis on all of pool C, so their cross-validation is somewhat too good.

**One warning per lesion:** when the score is above the cut-off for its number of visits (2, 3, or 4 and more). Each cut-off is the 92nd percentile of
benign lesions with that number of visits, so the target is 8 % and the 10 % limit has a margin. A separate cut-off per group means the number of visits
by itself cannot raise a warning.

**Choice:** 3 x 5 folds split by patient (v3's `folds()`, seeds 0 to 2). Noise, drift, pattern line, logistic model and cut-offs are fitted on the
training folds only. The candidate with the largest mean difference (melanomas flagged minus benign flagged) wins; within 2 percentage points the
simpler one (A, then B, then C). It is refitted on all of pool C and frozen in `training/wp4b/frozen.json`, committed **before** calibration is read.

## Check on calibration (once)
- Reported: share flagged for melanoma and benign, their difference and ratio, 95 % intervals from 2,000 resamples of patients (seed 0); the same by
  number of visits; how many could not be judged.
- **Pass rule: melanomas are flagged at least twice as often as benign lesions, and the 95 % interval of the difference is above zero.**
- **Limit: at most 10 % of benign lesions flagged.** Reported as kept or not. A pass also needs this.
- If it fails, the report says so and the work stops. **No second attempt on these lesions.**

## Known limits
- 40 melanomas to build on and 22 to check: only a large effect can pass.
- Noise is estimated from visits months apart, because no lesion was photographed twice on one day.
- Sources differ in cameras and in melanoma rate, so a difference may partly be a source effect.
