# WP5 protocol: "not a dermoscopy image" rejector, version 2

Written 24 Dec 2026 on branch `wp5-reject`, **before any version 2 model was fitted and before any DDI image was run
through any model**. Version 1 (`PROTOCOL_rejector.md`) rejected 98.6 % of SCIN test photos but only 35.8 % of
PAD-UFES-20. Version 1, the website, the existing models and every existing threshold stay unchanged.

## Model
As version 1: L2 logistic regression on the standardised 256-number embedding of the unchanged v2 image classifier
(mean of 8 views, computed as the website does it). Class weights are balanced, because there are more photos than
dermoscopy images. C is chosen from {0.001, 0.01, 0.1, 1} by cross-validation AUROC; within 0.001 the smaller C wins.

## Training images (development half only where a set is split; seed 0)
| Target | Source | Images | Unit kept together |
|---|---|---|---|
| Reject | SCIN phone photos, as version 1 | 2,000 | case group |
| Reject | MILK10k clinical close-ups | 2,000 | lesion |
| Reject | PAD-UFES-20 phone photos, all | 2,298 | patient |
| Accept | ISIC serial dermoscopy, as version 1 | 1,000 | patient |
| Accept | MILK10k dermoscopy, as version 1 | 1,000 | lesion |

- **MILK10k is split by lesion.** A lesion's close-up and dermoscopy image are always on the same side of the
  development/test split and in the same cross-validation fold. No close-up is used from a lesion whose dermoscopy image
  is in the test half. The scripts check this.
- PAD-UFES-20 was version 1's independent test. It is training data here and is no longer a test set.

## Cut-off (training data only)
5 folds, stratified and grouped by the units above, seed 0, scaling fitted inside each fold. The cut-off is the 99th
percentile (higher) of the pooled out-of-fold dermoscopy scores, so at most 1 % of dermoscopy is rejected; an image is
rejected when its score is above it. The model is refitted on all training images. Coefficients stay in
`training/data/wp5/` (git-ignored). SHA-256, C and cut-off go to `frozen_rejector_v2.json`, committed **before** scoring.

## Final test: scored once, nothing changed afterwards
- **Should reject: DDI**, all 656 images. DDI was never used for training, choosing or checking anything.
- **Should accept:** 250 ISIC serial and 250 MILK10k dermoscopy images from the test half that version 1's test did not
  use (seed 0). Some serial patients also had another lesion in version 1's test.
- **Reported:** share rejected with 95 % intervals; for DDI also by skin tone group (Fitzpatrick I-II, III-IV, V-VI) and
  by malignant or benign; AUROC of the score; and how many photos that get through pass every other per-image check
  (unfamiliar-image distance, blur or glare, lesion found, outline confidence 0.85), by the same groups.
- **DDI has no patient ID.** Its intervals are by image and are probably narrower than they should be, because several
  images can come from one patient. Dermoscopy intervals are by patient (serial) or lesion (MILK10k).
- The script refuses to run if its results file exists, or if the frozen file is not committed. It was rehearsed only on
  development images, with version 1's model.

## DDI terms
Stanford University School of Medicine Dataset Research Use Agreement, accepted 24 Dec 2026: personal, non-commercial
research only; no distributing, publishing or reproducing any part; no sharing the download link; no modifying or creating
derivative works; no re-identification; not for patient care.
- The files are kept outside the repository. No DDI image, metadata row, file name or per-image result is committed or
  written to a log. Embeddings and scores are held in memory only and discarded. Images are not viewed.
- Only totals and group results are reported. DDI is not used for training, so no released model is derived from it.

## Limits
- One external photo set; other cameras, apps and non-skin pictures are not tested.
- MILK10k has no patient ID, so one patient can be on both sides.
- Using this rejector on the website would be a separate decision.
