# Methods note, paper version 2

This note describes how the version 2 results were made. The numbers are in `results.md`, and at full precision in `results.json`.

All follow-up visits are **simulated** from single public ISIC images. The results describe how the method behaves on this simulation. They are not clinical performance.

## Order of work

1. The lesion groups, the new split, the retrained models, every cut-off and the coverage variant were fixed using training, validation and calibration lesions only.
2. These choices were committed as **`49aa7908fe5d40c8bf8d7bdf79ebb04f156748ff`** (the freeze, 13 December 2026, 19:29). They are in `training/sequence/paper_v2/frozen.json`.
3. The test lesions were then evaluated.

**The test run was started twice.**
- **First run.** The script first recalculates 70 published v0.1.0 values and stops if any differs. Two did: the single-visit AUROC (0.683751 instead of 0.683726) and AUPRC (0.584977 instead of 0.584983). It stopped before writing or showing any result, so no new-model result was seen before the fix.
- **Cause.** The new script recalculated the log-odds from the melanoma probability, with a lower limit of 0.00001. Five test lesions are below that limit and became tied, which changed the order of 4 of 40,506 lesion pairs. Version 0.1.0 ranks lesions by the log-odds saved with each visit.
- **Fix.** Both models now use the saved log-odds for ranking (commit `425909e79e37dd15a150d468946c986a9d4f196c`). No model, split, cut-off or coverage variant changed, and the comparison tolerance stayed the same.
- **Second run.** All 70 values matched and the results were written. Both runs are in `run.log`.

The frozen evaluation was repeated once on the same test lesions only to save per-lesion scores (`per_lesion_scores.csv`), with all 871 values in `results.json` reproduced with no differences and no choice changed.

The v0.1.0 results on these test lesions were known before this work began. The new choices did not use them, but the test set is not untouched.

## Test lesions

The test set is the 430 ISIC 2017 test images used throughout the project.

| Step | Lesions left |
|---|---|
| Chosen test images | 430 |
| Expert outline covers between 0.5 % and 65 % of the picture (14 removed: 13 too large, 1 too small) | 416 |
| At least two visits with a measurable outline in the drawn follow-up (`ISIC_0013207` removed) | **415** |

Version 0.1.0 and version 2 are scored on the same 415 lesions with the same simulated follow-up. Of these, 157 count as progressed: 61 changing melanomas, 17 melanomas without visible change and 79 benign lesions with suspicious change. The other 258 are benign without suspicious change. The website would refer `ISIC_0013207` without a category.

## 1. Lesion groups and the new split

**Grouping.** We compared 3,507 images: all 2,150 of ISIC 2017 and the 1,357 ISIC 2019/2020 images used by the sequence model. Two images were linked if any of these was true:
- their pictures matched in at least 15 distinct SIFT points under one shift, rotation and zoom;
- the ISIC archive or dataset tables gave them the same lesion or patient number;
- they were already in one near-duplicate group of the earlier split.

**Threshold.** The limit of 15 points was chosen on pairs without a test image. All 32 such pairs at or above it showed the same lesion by eye. The best wrong pair had 14 points, all on a ruler. This gave 3,040 groups, 170 of them with more than one image. The two known near-duplicate test images (`ISIC_0012756` and `ISIC_0013184`) are in one group.

**Overlap in v0.1.0.** Eight groups (16 images) spanned more than one part of the v0.1.0 split, and four of them included a test image. `results/paper_2026-12-13/results.md` reports zero shared lesions. That check used only the earlier near-duplicate groups, which are incomplete, so the statement is wrong. The file is kept unchanged as the baseline.

**New split.** The test set stayed the same. Images that shared a group with a test image were removed from the other parts, and the remaining groups were kept whole. Four images were removed and four moved. Sizes are 860 training, 329 validation, 358 calibration and 416 test lesions (v0.1.0: 858, 329, 364 and 416).

**Training.** The sequence model was retrained with the unchanged training code and seeds (base 0, networks 0 to 4). The single-visit calibration and cut-offs were refitted. The growth rule has nothing to train.

**Conclusion.** The grouped split does not change any of the four conclusions checked: the sequence model beats the single visit, it beats the growth rule, coverage with a single quantile stays below 0.88, and no changing melanoma is marked routine.

Removing four lesions also shifts the random follow-up drawn during training. Small differences between the versions are therefore partly chance. The 95 % interval of the AUROC difference (new minus v0.1.0) is -0.006 to +0.005.

### With and without the 10 test lesions the image models had seen

The outline model (U-Net) and the image classifier were trained in an earlier phase and were not retrained. Ten scored test lesions share a lesion or patient with the images used to train or select them. An eleventh, `ISIC_0015153`, is marked in the split file but was already removed because of its outline size.

| Sequence model | v0.1.0, all 415 | New, all 415 | v0.1.0, 405 | New, 405 |
|---|---|---|---|---|
| AUROC | 0.961 | 0.960 | 0.959 | 0.959 |
| AUPRC | 0.950 | 0.951 | 0.948 | 0.948 |
| Brier score | 0.076 | 0.073 | 0.077 | 0.074 |
| Calibration error | 0.050 | 0.038 | 0.052 | 0.041 |
| Sensitivity | 0.854 | 0.866 | 0.848 | 0.861 |
| Specificity | 0.919 | 0.915 | 0.917 | 0.913 |
| Precision | 0.865 | 0.861 | 0.859 | 0.855 |
| F1 | 0.859 | 0.863 | 0.853 | 0.858 |

| Single visit, main cut-off | v0.1.0, all 415 | New, all 415 | v0.1.0, 405 | New, 405 |
|---|---|---|---|---|
| AUROC | 0.684 | 0.684 | 0.682 | 0.682 |
| AUPRC | 0.585 | 0.585 | 0.580 | 0.580 |
| Brier score | 0.217 | 0.216 | 0.216 | 0.215 |
| Calibration error | 0.060 | 0.054 | 0.054 | 0.049 |
| Sensitivity | 0.287 | 0.318 | 0.285 | 0.318 |
| Specificity | 0.903 | 0.876 | 0.906 | 0.878 |
| Precision | 0.643 | 0.610 | 0.642 | 0.608 |
| F1 | 0.396 | 0.418 | 0.394 | 0.417 |

The growth rule AUROC is 0.743 on all 415 lesions and 0.737 on the 405.

## 2. Conformal coverage

The target was 0.90, with 0.88 to 0.92 accepted. The calibration lesions (358) are not used for training or for any cut-off. They set only the conformal quantiles, the choice between the two variants and the limit on disagreement between the networks.

**Variants.** The marginal variant uses one quantile for all lesions. The class-conditional variant uses one for progressed and one for not progressed lesions. Repeated cross-validation inside the calibration lesions chose the class-conditional variant, because its worse-covered class had the higher coverage (0.900 against 0.841).

| Test coverage | v0.1.0 | New, marginal | New, class-conditional (chosen) |
|---|---|---|---|
| Per lesion | 0.848 | 0.872 | **0.904, target met** |
| Per visit | 0.829 | 0.847 | **0.879, target missed** |
| Not progressed, per lesion | 0.872 | 0.915 | 0.888 |
| Progressed, per lesion | 0.809 | 0.803 | 0.930 |
| Melanoma without visible change, per lesion (17) | 0.118 | 0.059 | 0.412 |
| After visit 2 | 0.752 | 0.771 | 0.822 |
| After visit 3 | 0.849 | 0.879 | 0.899 |
| After visit 4 | 0.916 | 0.921 | 0.942 |
| After visit 5 | 0.927 | 0.927 | 0.938 |

**Why v0.1.0 missed.** Three patterns stand out:
- **Melanomas without visible change** are rarely covered, on calibration (2 of 12) as well as on test (2 of 17). They count as progressed but do not look it.
- **Short follow-up** is covered less. After two visits, v0.1.0 coverage is 0.816 on calibration and 0.752 on test.
- **The image source differs.** All test images are from ISIC 2017, but only 110 of the 364 v0.1.0 calibration lesions are. Those had a coverage of 0.873, against 0.922 for ISIC 2019 and 0.910 for ISIC 2020.

These are patterns, not a proven cause.

**Per-visit coverage.** The quantiles are fitted on the last visit of each lesion, so the method gives no guarantee for earlier visits. Nothing was adjusted after the per-visit target was missed.

## 3. Safety checks

Each simulated test visit was outlined again with the website's eight views. The outline confidence is how well those eight outlines agree. Of 4,160 test visits, 630 were below the website's limit of 0.85 and 10 had no outline. Each visit is listed in `outline_confidence_test.csv`.

A lesion gets no category if any of its visits fails a check. The counts below include every check the website uses: glare, blur, unfamiliar image, failed alignment, model uncertainty, outline confidence and missing outline.

| | v0.1.0, old checks | v0.1.0, all checks | New, old checks | New, all checks |
|---|---|---|---|---|
| Changing melanomas (61): specialist | 45 | 30 | 47 | 32 |
| Changing melanomas: routine | 0 | 0 | 0 | 0 |
| Changing melanomas: no category | 16 | 31 | 14 | 29 |
| Melanomas without visible change (17): specialist | 2 | 1 | 3 | 2 |
| Melanomas without visible change: shortened interval | 2 | 1 | 3 | 2 |
| Melanomas without visible change: routine | 6 | 5 | 6 | 4 |
| Melanomas without visible change: no category | 7 | 10 | 5 | 9 |
| All lesions without a category | 106 (25.5 %) | 172 (41.4 %) | 92 (22.2 %) | 160 (38.6 %) |

The outline check alone adds 66 lesions without a category for v0.1.0 and 68 for the new model. `results.md` lists them. A missing outline was never the only reason. "No category" means the lesion is referred to a clinician, so it is a safe result, but more than a third of lesions get no automatic category.

## 4. Single-visit cut-offs

Both rules were written in `training/sequence/paper_v2/choose.py`, line 48, and committed in the freeze.
- **Main, 0.4093:** 95 % of validation lesions that did not progress are below it. The sequence model's referral cut-off uses the same rule.
- **Second, 0.1897:** 95 % of validation lesions that progressed are at or above it. It is the only other cut-off rule in the project, and it shows the opposite trade-off.

| New model, test | Main | Second |
|---|---|---|
| Sensitivity | 0.318 | 0.987 |
| Specificity | 0.876 | 0.089 |
| Precision | 0.610 | 0.397 |
| F1 | 0.418 | 0.567 |

The main cut-off aimed at a specificity of 0.95 and reached 0.876 on the test lesions. The second flags almost every lesion. Its F1 is higher, but the main cut-off stays the main result because that was decided before the test run.

## What did not reproduce or could not be done

| What | Where |
|---|---|
| The first test run did not reproduce two v0.1.0 values. Fixed as described above. | `training/sequence/paper_v2/evaluate_v2.py`, lines 62-64 |
| The outline model and the image classifier were not retrained. This needs a GPU and the full image sets. The separate 405-lesion results address the known overlap. | `training/melanotrack_ml/` |
| Outline confidence for calibration, validation and training visits was not complete when these results were committed. No result here uses it. | `training/sequence/paper_v2/outline_confidence.py` |
| Lesion numbers exist for 163 and patient numbers for 21 of the 430 test images. Picture matching covers the rest, so some overlap may remain. | `training/sequence/paper_v2/grouping.py` |
| The ISIC 2019/2020 images that trained the classifier were compared with the test set by archive number only, not by picture. | `training/sequence/paper_v2/grouping.py` |
| Repeating the picture matching changed the point count of 135 of 134,673 pairs, by at most 7 points. None crossed the limit, so the groups are the same. The exact cause was not found. | `training/sequence/paper_v2/grouping.py` |
| Outline confidence uses eight views. The measurements given to the models use one view, as in v0.1.0. | `training/sequence/build_sequences.py` |

## Changes to existing code

None to the training code, the website, the v0.1.0 model or its results. `.gitignore` gained one rule, so that retrained model weights are not committed. All other code is new, in `training/sequence/paper_v2/`. The website still runs the same version as before.

Everything ran in `D:\ml-venv` (Python 3.11.9). All library versions are in `results.json` under `environment`.

_Added afterwards: the full per-visit outline confidence table (`outline_confidence_all.csv`, 19,670 visits) was committed after the results. It affects no reported value._

_The `split` column of `outline_confidence_all.csv` is the v0.1.0 partition (858 train, 329 val, 364 cal, 416 test), not the grouped split (860 train, 329 val, 358 cal, 416 test). `outline_split_map.csv` gives both per lesion. No reported value uses this table._
