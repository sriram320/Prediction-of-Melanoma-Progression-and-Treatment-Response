# WP7 protocol: false alarms of v2, v3 and the wp4b warning on new UQ patients

Written 24 Dec 2026 on branch `wp7-uq` (from `wp4b-flags`), **before any of these lesions was measured or scored**. Models, checks and cut-offs are frozen;
nothing is fitted or changed here, and nothing changes afterwards. The website and `main` stay as they are.

**Question:** how often do the frozen models raise an alarm on lesions that were followed up and not found to be cancer? No cancer is in the set, so this
**measures false alarms only and says nothing about finding melanomas**.

## Data and licence
- Dataset: Ghahari N. et al. *A longitudinal dataset of tile and corresponding dermoscopic images with metadata for identifying skin cancers.* UQ eSpace (2025),
  doi 10.48610/a13deaf.
- Paper: Ghahari N., Caffery L., Betz-Stablein B., Mothershaw A., Jayasinghe D., Primiero C., Chandra S. S., Torrano J., Soyer H. P., Janda M. *A longitudinal
  dataset of tile and corresponding dermoscopic images with metadata for identifying skin cancers.* Sci Data 12, 1602 (2025), doi 10.1038/s41597-025-05880-2
  (the article itself is CC BY-NC-ND 4.0).
- **Terms, as given by the project owner from the UQ eSpace record: permitted re-use with full citation of the dataset and of the paper.** The archive holds no
  licence file and the eSpace page could not be read automatically.
- Images, tables and per-lesion results stay out of git (`training/data/wp7/`, `D:\datasets\uq_wp7\`). Only totals and group results are committed.

## Time between visits
**Real dates are not released.** Checked: the tables, file names, photo metadata and file times of the archive, and the paper. They give visit numbers only.
The paper gives the **plan**: imaging "every six months" for two or three years; the control arm of the high-risk study had one more session at 24 months.

All three models use elapsed time: v2 as an input per visit, v3 as "months of follow-up", the wp4b warning as change per year. None can be run strictly without it.
So the plan is used and called a plan: **visit N counts as 6 x (N - 1) months**. No date is made up.

How good a stand-in it is was measured on patients who are also on ISIC, where real day numbers exist (`timing.py`, `timing_v2.py`; calibration lesions,
answers compared without labels; these figures were seen before this protocol was written):
- Real minus planned gap (258 patients, 1,024 gaps): median -6 days, middle half -29 to +5, middle 90 % -68 to +48.
- Same answer with the plan as with real days: v3 99.4 % of 983 lesions, wp4b 99.5 % of 983 lesions, v2 99.2 % of 120 lesions (seed 0).

A model is run if at least 95 % of answers stay the same. All three pass. **For v2 this is weak evidence:** it answered only 9 of the 120 lesions
(8 with the plan) and one of those changed; the rest agree because v2 gave no answer either way. Its risk moved by 0.0017 at the median, 0.149 at most.

## Lesions
`pick.py`, from names, tables and tiny thumbnails; no model output is used.
1. Dermoscopy lesions of patients **without any photo in our serial data** (the same photo = mean colour difference of at most 0.5 out of 255 between 24 x 16
   thumbnails; no pair fell between 0.5 and 1.5).
2. The same comparison with the 2,096 Queensland photos on ISIC that we never downloaded (some trained the image classifier). **A patient with any match is dropped.**
3. Two or more visits, visit numbers 1 to 7, one photo per visit (the file name without a suffix first).
4. Not diagnosed as cancer: no table row of the lesion says melanoma, basal cell or squamous cell carcinoma. Lesions without a table row or with an unclear
   "other" diagnosis are left out. Atypical melanocytic proliferation and actinic keratosis are not cancer and stay in.

| Step | Lesions | Patients |
|---|---|---|
| Dermoscopy lesions with a readable name | 9,382 | 458 |
| Patient has no photo in our serial data | 3,029 | 200 |
| No patient match among the 2,096 other ISIC photos (196 photos, 193 lesions, 6 patients matched) | 2,827 | 194 |
| Two or more visits | 1,133 | 74 |
| **Not diagnosed as cancer (7 lesions with basal or squamous cell carcinoma left out)** | **1,126** | **74** |

5,377 photos. Visits per lesion: 2 (121), 3 (131), 4 (382), 5 (64), 6 (102), 7 (326). General-population patients 1,107 lesions, high-risk patients 19. Called benign by eye
1,115; tissue-tested and not cancer 11 (5 seborrheic keratosis, 3 actinic keratosis, 2 nevus, 1 atypical melanocytic proliferation).

## Scoring, once
`run.py`: installed v2 (website adapter, every check on); v3 exactly as in its test run (`models.py` reproduces all 1,883 stored v3 test outcomes); the frozen wp4b
warning (reproduces its calibration result, 11/22 and 262/3,079). v3's safety check reuses v2's 8-view analysis of the same photo; `check.py` shows the
measurements are identical. The run can be resumed, and refuses to start once scores exist.

## Reported
- **False alarm:** v2 or v3 gives shortened interval or specialist referral with every check on; the wp4b warning fires. As a share of all lesions (main figure)
  and of lesions with an answer.
- **No answer:** v2 or v3 gives no category (the website then refers to a dermatologist, so for the patient this is also a visit); for wp4b, the photos do not
  line up. A lesion the software fails on counts as no answer.
- 95 % intervals from 2,000 resamples of patients (seed 0). Also by number of visits, patient group, and tissue-tested or not; patients with at least one false alarm;
  reasons for no answer.

## Known limits
- Planned, not real, times. New patients, but the same university as most of v3's benign training lesions, so other clinics may differ.
- Most lesions were called benign by eye and follow-up, without a tissue test.
- A patient could still be on ISIC under photos that differ from all of these; that cannot be seen.
