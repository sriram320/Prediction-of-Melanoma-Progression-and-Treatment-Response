# Model v2 on REAL follow-up: ISIC archive serial dermoscopy (2026-12-20)

This is the first run of the installed model (`models-v2` release, every safety check on) on real repeat visits
instead of simulated ones. Research only.

## Data

- **Source:** the public ISIC archive metadata snapshot (10 Dec 2026). Lesions with dermoscopic images on two or more
  `acquisition_day`s. Images by the University of Queensland (1,562), MEL-SELF (581), ViDIR (202) and MSK (125). The
  licences (CC-BY, CC-BY-NC, CC-0) and attribution of each image are listed in `images.csv`.
- **Leakage guard:** a lesion is dropped if any of its images is in ISIC 2017, ISIC 2019 training or ISIC 2020
  training, because the image models or the sequence model saw those images. This dropped 8,748 serial lesions.
- **Kept:** all 34 melanoma lesions (in situ, invasive or NOS) and 600 randomly sampled benign lesions. That is 634
  lesions from 208 patients and 2,470 images, with 2-11 visits (median 3) over a median of 12 months.
- **Scored:** 625 lesions (33 melanomas from 23 patients). The other 9 had no risk score, either because no outline
  was found or because the label was unknown.
- **Code:** `vyshnavi/training/temporal/isic_serial.py`, then
  `evaluate_real.py --prefixes --procs 4 --draft 1500`. Draft decoding reads the JPEG at about 1,500 px. On 19 sequences
  checked against full-size decoding, the risk changed by 0.005 on average (largest change 0.07), and one reason code
  changed (network disagreement became an ambiguous conformal set).

## Results (last visit of each lesion; intervals are 95 % patient bootstrap)

| | Real follow-up (this run) | Simulated follow-up (paper v2) |
|---|---|---|
| Sequence-model AUROC | **0.836** (0.747-0.895) | 0.960 (0.941-0.977) |
| Single-image AUROC, last visit | **0.899** (0.805-0.959) | 0.684 |
| Sequence minus single image | -0.062 (-0.148 to +0.020) | +0.276 |
| AUPRC (melanoma prevalence 5 %) | 0.225 | 0.951 (prevalence 38 %) |
| Lesions given no category (referred) | **92 %** | 39 % |

**Main finding: registration fails on real follow-up.** The visits could not be aligned for 91 % of lesions
(`registration_uncertain`). On simulated visits, alignment almost always works, because each earlier "visit" is a
warped copy of the same photo with the same skin texture. On 12 real pairs that I checked, the production aligner
succeeded for 1. Whole-image SIFT found only 0-5 consistent matches per pair, at both 300 px and 1,024 px. A failed alignment always ends in referral, so the safety design
works as intended. But the model gives a category to only 8 % of real lesions.

The other reasons a lesion was referred: low image quality 15 %, the five networks disagreeing 13 %, an ambiguous
conformal set 7 %, a weak outline 1 %, an unfamiliar image 0.5 %.

**Categories when one was given (48 lesions):**

| | Specialist | Shortened | Routine |
|---|---|---|---|
| Melanoma (4) | 4 | 0 | 0 |
| Benign (44) | 6 | 2 | 36 |

No melanoma was marked routine. Every melanoma was referred or flagged from its second visit on.

**The sequence model adds nothing over one image yet.** Its risk ranks real lesions slightly worse than the
single-image melanoma probability at the last visit. The difference is not significant with 33 melanomas. Averaging
the two gives 0.884. The 55 lesions whose visits did align (4 melanomas) score AUROC 0.98, which is too few to mean
much, but it fits the idea that alignment is the bottleneck.

## Change flags fitted on real benign follow-ups (`change_flags_check.json`)

Thresholds were fitted on benign lesions of 70 % of patients and checked on the other 30 %. At least one flag fired
for 17 % of benign lesions but for only 1 of 13 melanomas. Without reliable alignment, measured size and shape change
mostly reflect camera distance and angle. The enlargement threshold came out at +47 % diameter per year. **Do not
install these thresholds.** They need working registration, or a physical scale (mm per pixel), first.

## What this means for next steps

1. **Fix alignment for real visits first.** Options: match points inside the lesion instead of on the skin, use a
   learned matcher, or compare scale-free features that need no alignment. Then re-run this evaluation.
2. Fine-tune the sequence model on real serial data (the 8,748 ISIC lesions dropped here are usable for training,
   kept apart from these 634 test lesions), and recalibrate the conformal sets.
3. Until then, the single-image melanoma probability is the stronger signal on real data. That supports the open
   question about letting a high single-image probability force a referral.
