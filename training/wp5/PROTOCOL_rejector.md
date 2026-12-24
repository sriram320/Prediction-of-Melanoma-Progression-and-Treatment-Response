# WP5 protocol: a small "not a dermoscopy image" rejector

Written 24 Dec 2026 on branch `wp5-reject`, **before any embedding was computed for it**. The development-half findings
of `results/wp5_2026-12-24/` had been seen (v2's unfamiliar-image check rejects 8 of 500 SCIN photos). The test half
has not been read. The website, the existing models and every existing threshold stay unchanged.

## Model
- **Input:** the image classifier's 256-number embedding, the mean over 8 views, computed exactly as the website does
  it (upload cleaning, full decoding, the v2 classifier unchanged). No outline step.
- **Model:** logistic regression (L2) on the standardised embedding. Target: 1 = not dermoscopy (SCIN), 0 =
  dermoscopy. Class weights equal (the sample is balanced).
- **C:** chosen from {0.001, 0.01, 0.1, 1} by the cross-validation AUROC below; on a tie within 0.001, the smaller C.

## Training images: development half only, seed 0 (`numpy.random.default_rng(0)`)
- 2,000 SCIN images, one image per case (drawn case, then drawn image).
- 2,000 dermoscopy images the classifier never saw: 1,000 ISIC serial (one per lesion) and 1,000 MILK10k.

## Cut-off (fixed from training data only)
- 5-fold cross-validation grouped by unit (SCIN case group, serial patient, MILK10k lesion), stratified, seed 0; the
  standardisation is fitted inside each fold.
- **Cut-off:** the 99th percentile (higher) of the pooled out-of-fold scores of the **dermoscopy** images, so at most
  1 % of them are rejected. An image is rejected when its score is **above** the cut-off.
- The model is then refitted on all 4,000 images. Its coefficients go to `training/data/wp5/rejector.json`
  (git-ignored); the SHA-256, cut-off, C and out-of-fold figures go to `training/wp5/frozen_rejector.json`, committed
  **before** the test half is scored.

## Test half: scored once
- Seed 0: 500 SCIN images (one per case), 250 ISIC serial and 250 MILK10k images, from the test half. The scoring step
  refuses to run if its results file exists.
- **Reported:** share rejected for SCIN, ISIC serial, MILK10k and all dermoscopy, with 95 % intervals (cluster
  bootstrap by unit; Wilson where the count is 0 or all); AUROC of the score, SCIN against dermoscopy.
- **SCIN images that get through:** each goes through every other per-image check as the website runs it
  (unfamiliar-image distance, blur and glare, lesion found, outline confidence 0.85); how many pass all of them.
- Nothing is changed after scoring.

## Limits
- SCIN is one source of non-dermoscopy photos; other cameras, apps or non-skin pictures are not tested.
- MILK10k has no patient ID, so one patient can be in both halves.
- The classifier's near-duplicate merging cannot be checked for the dermoscopy sets (as in the v3 protocol).
- Using the rejector on the website would be a later, separate decision.

## Note added 24 Dec 2026: PAD-UFES-20, an independent "should reject" set
Added after the test half had been scored (493 of 500 SCIN rejected) and **before any PAD-UFES-20 image was run through
the classifier or the rejector**. PAD-UFES-20 was only downloaded, counted and hashed before (`datasets-audit`); it was
not used to train, choose or check anything.
- **Images:** all 2,298 PAD-UFES-20 images from the ISIC archive (smartphone close-up photos of skin lesions, CC-BY,
  Federal University of Espirito Santo), 1,373 patients. All "should reject". No ISIC ID overlap with the classifier's
  training files (`datasets-audit`).
- **Same model and cut-off** as frozen in `frozen_rejector.json`; nothing is fitted or tuned. Images are processed as
  above (upload cleaning, full decoding, submitted as dermoscopic).
- **Scored once** (the script refuses to run if its results file exists). **Reported:** share rejected with a 95 %
  interval by patient (cluster bootstrap; Wilson where 0 or all), the same split by diagnosis (`diagnosis_3`, else
  `diagnosis_1`), and how many of the images that get through also pass every other per-image check.
- Nothing is changed after scoring.
