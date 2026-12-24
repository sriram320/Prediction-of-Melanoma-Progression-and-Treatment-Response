# WP5 protocol: does v2's unfamiliar-image check reject images that are not dermoscopy?

Written 24 Dec 2026 on branch `wp5-reject`, **before any image was run through the check**. No model, threshold or
website file is changed. No new rejector is built here.

## The check as it is
- **Unfamiliar image:** the v2 adapter flags an image `out_of_distribution` if its modality is not `dermoscopic`, or if
  the Mahalanobis distance of its classifier embedding (8 views) is above `tau_ood` (stored in `classifier_ood.npz`).
  `tau_ood` is the 99th percentile of the distances of the classifier's validation images (ISIC 2019/2020 and 2017
  validation split); the mean and covariance were fitted on training images.
- **Other per-image checks** (reported beside it, never instead of it): blur or glare (`low_image_quality`), no lesion
  outlined, and the backend's outline-confidence limit 0.85 (`segmentation_low_confidence`).
- **A single visit never gets a category** (the website records a baseline only). A category needs two visits, and the
  website refuses to store the same file twice in one lesion.

## Images
All images are submitted **as dermoscopic**, the worst case: an image labelled clinical is rejected by rule (this is
checked on a few images and reported).

**Should reject: SCIN** (Google, phone photos of skin conditions), from `training/data/datasets/scin/`, licence below.
All images of the development cases are used. Cases that share an identical image file are grouped and stay in the same
half.

**Should accept: dermoscopic images that the classifier and its threshold never saw.** Two sets, reported separately:
- **ISIC serial:** images of the v3 calibration and test patients (the classifier's pool C is excluded) whose ISIC ID is
  above ISIC 2017's range and absent from both the ISIC 2019 and the whole ISIC 2020 ground-truth files. One image per
  lesion, chosen by the smallest md5 of `wp5img:<isic_id>`.
- **MILK10k dermoscopic:** the dermoscopic image of each MILK10k lesion (no ID overlap with the ISIC 2019 or 2020
  files, checked in `datasets-audit`).

Caveats: the classifier's near-duplicate merging cannot be checked for these IDs (as in the v3 protocol). These
accept-set images were never used by the classifier, but the serial ones were used by v3's measurement; no v3 score is
computed here.

## Split
Development or test half by the parity of md5 of `wp5:<unit>`, where the unit is the SCIN case group, the ISIC serial
patient, or the MILK10k lesion (MILK10k has no patient ID, so one patient can be in both halves). **The test half is not
scored now.** The script refuses to process test rows.

## Amendment 1 (24 Dec 2026): a sample instead of the whole development half
Made because of run time. It was made **after** a trial run (45 SCIN, 8 accept images) and after 24 items of the full run
had been saved, in which every SCIN image seen had got past the check. No threshold or check changed, and the sample
is drawn by seed, not by results.
- **Sample, development half only, seed 0 (`numpy.random.default_rng(0)`), one image per case:** 500 SCIN cases (one of
  the case's images, drawn with the same generator), 250 ISIC serial lesions and 250 MILK10k lesions.
- **Saved results** for sampled images are reused unchanged.
- **Test A (two different photos) is dropped**, because it needs two images per case. **Test B (near-copy, upper
  bound) is kept** for every sampled SCIN image that passes the unfamiliar check.
- **Full-path check:** on 10 sampled images per set, chosen among those not reused.
- **Intervals:** cluster bootstrap as before; where a count is 0 or all, the Wilson score interval is given instead,
  because a bootstrap gives a zero-width interval there.
- Numerical libraries are limited to one thread per process.

## Running it, as the website does
For each image, in the website's own environment (`backend/.venv`): the backend's upload cleaning (`prepare_scan`:
re-saved, EXIF removed), the ml-service's decoding, then the v2 adapter's analysis and per-image checks. On 30 images the
result is compared with a full `POST /infer` call plus the backend's safety wrapper; if any reason code differs, the run
stops.

**Would a SCIN photo get a category?** (only for SCIN development images that pass the unfamiliar-image check), through
the full `/infer` call and safety wrapper, visits 6 months apart:
- **A, two different photos (primary):** every development case with two or more images, using the case's first two in
  listed order. Both must pass the unfamiliar check; otherwise the case counts as not getting a category.
- **B, near-copy (upper bound):** each passing image as visit 1, and the same picture saved again as a JPEG of quality
  90 as visit 2. The bytes differ, so the website would accept it.

## Reported (development half only)
- SCIN: share rejected by the unfamiliar check (should be high), and share **getting through**; then share passing every
  per-image check.
- Accept sets: share **wrongly rejected** by the unfamiliar check, and share failing any per-image check.
- Categories given in A and B, with counts per category (routine, shortened, specialist), out of all development cases
  (A) and all development images (B).
- Median and percentiles of the distance per set, and the AUROC of the distance for separating SCIN from each accept set
  (descriptive; no threshold is chosen from it).
- **95 % intervals:** 2,000 bootstrap resamples of the units above (seed 0).
- By SCIN shot type: descriptive only.

## SCIN licence
SCIN Data Use License (`results/wp5_2026-12-24/SCIN_LICENSE.txt`, copied from the official repository
`github.com/google-research-datasets/scin`). It grants a worldwide, royalty-free right to reproduce, share and adapt the
data, requires attribution and indication of changes, and forbids any attempt to re-identify or re-link data subjects.
The repository describes the data as intended for health education and research. Images are not committed; results
report counts and shares only. Attribution: the SCIN dataset, Google Health (Ward et al.).

## Output
`results/wp5_2026-12-24/` (results.json, results.md, SCIN_LICENSE.txt); working files and images stay in
`training/data/wp5/` (git-ignored). Committed on `wp5-reject`, not merged.
