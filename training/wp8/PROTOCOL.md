# WP8: does total tumour volume shrink? (objective O5, serial CT)

Written on 25 Dec 2026 and committed before any model was trained. Research only, not for clinical use.

## Data
- **Longitudinal-CT**, University of Tübingen: 300 melanoma patients, one baseline and one follow-up whole-body CT each, tumours outlined by two radiologists.
- **Unofficial mirror.** The official server (fdat.uni-tuebingen.de) did not answer on 25 Dec 2026, so the files come from
  huggingface.co/datasets/linghs007/Longitudinal-CT, revision `42d48bb26822777a87df777a2e5c94077314401d`, which holds all 300 patients.
  They will be rechecked against the official files when the server is back (names, sizes and CRC-32 of every file in the patient zips).
- **Licence: CC BY-NC 4.0**, as in the DOI record of the university. The mirror's label "CC BY 4.0" is not followed.
- **Citation:** Küstner T, Peisen F, Gatidis S, et al. *Longitudinal-CT*. University of Tübingen, 2025. doi:10.57754/FDAT.75kj1-64747. Gatidis S, et al. *A longitudinal whole-body CT
  dataset with manually annotated tumor lesions*. Scientific Data 13, 1139 (2026). doi:10.1038/s41597-026-07466-y.
- Only tables and masks were downloaded, no CT scan. Nothing per patient goes into git.
- **Excluded: 7 patients** listed as corrupted on the official autoPET IV page (01161aaa0b, 0e51011a4c, 65cfedc125, 7ef605fc8d, 8d3bba7425, e165421110,
  ebf11048b1). The mirror does not say whether its copies are corrected.
- **Not in the data:** age, sex, treatment type, dates of the scans. Treatment is therefore unknown to the model.

## Checks made before this protocol
- Volumes are computed from the masks. They agree with the table within 1% for 4,069 of 4,079 baseline and 3,095 of 3,103 follow-up lesions.
- 31 patients have 2 or 3 baseline images and 32 have 2 or 3 follow-up images (body regions). No lesion appears in two images of the same visit, so adding up all images counts each once.
- Merged lesions repeat the merged volume on several table rows. The masks hold it once, so it is counted once. (The mirror's own patient totals count it several times in 27 patients and are not used.)
- 356 gone lesions have a blank instead of 0 in the table. They are absent from the follow-up masks and count as 0.
- **Known before choosing the threshold:** among all 300 patients the total shrinks at all in 195 and by 30% or more in 176. No link between any input and the outcome was looked at.

## Outcome
- Ratio = total follow-up volume / total baseline volume, new lesions included.
- **Not assessable** lesions are left out of both totals: gone lesions whose expected place lies outside the follow-up scan, and new lesions whose place lies outside the baseline scan
  (from the dataset's propagated positions). Without this, an area that was not scanned would look like a tumour that went away.
- **"Shrinks" = the total falls by at least 30%** (ratio 0.70 or less). Smaller changes can come from outlining by hand; this limit is a judgement, not a clinical standard.
- A patient without any assessable baseline lesion is left out.

## Inputs, from the baseline scan only
Nine inputs, from **all** baseline lesions (also the not assessable ones, because knowing which those are needs the follow-up scan):
log total volume; log number of lesions; log volume of the largest lesion; number of different sites; and yes/no for liver, lung, lymph node, soft tissue or skin, any other site.
- **One-input baseline:** log total volume alone (logistic regression, C = 1).
- Limit: the outlines were matched side by side with the follow-up scan, so the baseline outlining may not have been blind to it.

## Split and model
- 30% of patients held out at random, stratified by outcome, seed 0. They are only counted until the single test.
- On the other 70%: 5-fold cross-validation, stratified, repeated 10 times (seeds 0 to 9), scaling fitted inside each fold.
- Candidates: logistic regression with C = 0.01, 0.1, 1, 10; gradient boosting with depth 1 or 2 and 50 or 100 rounds (learning rate 0.05, at least 20 patients per leaf).
- The highest mean AUROC wins. A boosting model must beat the best logistic regression by more than 0.01, otherwise the logistic regression is used.
- The winner is refitted on all training patients, frozen and committed. Then the held-out patients are scored once.

## Report
- AUROC with a 95% interval (2,000 bootstrap samples of patients) for the model and the one-input baseline, and the paired difference. Also AUPRC and Brier score.
- **Better than chance** only if the lower limit of the AUROC is above 0.50. **Better than the baseline** only if the interval of the difference is above zero.
- If it is not better than chance, the report says so and there is no second attempt.
- Described only, with the same frozen scores: a stricter outcome (at least 65.7% smaller, the volume equivalent of a 30% smaller diameter); the outcome without the not-assessable rule;
  the outcome without lesions whose follow-up volume is blank.
- The report states that treatment type is unknown, that all data are from one hospital, and that the files come from an unofficial mirror.
