# MelanoTrack paper results, version 2

Sequence model on SIMULATED follow-up of public ISIC images. Not clinical performance, and not the Week 14 gradient-boosted model.

- Choices frozen in commit `49aa7908fe5d40c8bf8d7bdf79ebb04f156748ff`; test run 2026-12-13T21:03:31+05:30
- v0.1.0 numbers reproduced first: 70 compared, 0 differences
- "New" = model retrained on the grouped split. Full-precision values are in `results.json`.

## Item 1. Grouped split

- 3507 images form 3040 groups (170 with two or more images). Without the archive ids (picture matches and the earlier groups only): 3064 groups.
- The known pair of test images is in one group: yes.
- v0.1.0 split: 8 groups spanned partitions (16 images); 4 of them included test images (4 test images). Without the archive ids: 5 groups, 2 with test images.
- Grouped split: 0 groups span partitions. Sizes: train 860, test 416, cal 358, val 329, excluded 4.
- Split file `training/sequence/paper_v2/split_grouped.csv`, SHA-256 `41380ce59582f0196b8e93eb07d894df9779d67d5e732c9c8e008509b85dbbb5`.

### Sequence model (415 test lesions, 157 progressed)

| Metric | v0.1.0 | New | Difference |
|---|---|---|---|
| AUROC | 0.961 | 0.960 | -0.001 |
| AUPRC | 0.950 | 0.951 | +0.001 |
| Brier score | 0.076 | 0.073 | -0.003 |
| Calibration error | 0.050 | 0.038 | -0.011 |
| Sensitivity | 0.854 | 0.866 | +0.013 |
| Specificity | 0.919 | 0.915 | -0.004 |
| Precision | 0.865 | 0.861 | -0.004 |
| F1 | 0.859 | 0.863 | +0.005 |
| AUROC 95% CI | 0.942 to 0.977 | 0.941 to 0.977 | |
| Conformal coverage (marginal, per lesion) | 0.848 | 0.872 | +0.024 |
| Growth rule AUROC | 0.743 | 0.743 | +0.000 |

### Single-visit model, main cut-off

| Metric | v0.1.0 | New | Difference |
|---|---|---|---|
| AUROC | 0.684 | 0.684 | +0.000 |
| AUPRC | 0.585 | 0.585 | +0.000 |
| Brier score | 0.217 | 0.216 | -0.001 |
| Calibration error | 0.060 | 0.054 | -0.006 |
| Sensitivity | 0.287 | 0.318 | +0.032 |
| Specificity | 0.903 | 0.876 | -0.027 |
| Precision | 0.643 | 0.610 | -0.033 |
| F1 | 0.396 | 0.418 | +0.022 |
| AUROC 95% CI | 0.628 to 0.736 | 0.628 to 0.736 | |

### Test lesions the image models never saw

The U-Net and the classifier could not be retrained here. 10 test lesions share a lesion or patient with their training or model-selection images. Without them (405 lesions left):

| AUROC | v0.1.0 | New |
|---|---|---|
| Sequence model | 0.959 | 0.959 |
| Single visit | 0.682 | 0.682 |
| Growth rule | 0.737 | 0.737 |

**Conclusion:** The grouped split does not change any of the four conclusions checked.

## Item 2. Conformal coverage (target 0.90, tolerance 0.02)

The calibration split (358 lesions) already existed and is used for nothing else but the disagreement limit. Variant chosen on calibration data: **class_conditional**.

| Test coverage | v0.1.0 | New, marginal | New, class-conditional |
|---|---|---|---|
| Per lesion (415) | 0.848 | 0.872 | 0.904 |
| Per visit (1000) | 0.829 | 0.847 | 0.879 |
| Lesions with exactly one outcome | 0.923 | 0.949 | 0.961 |

Chosen variant per lesion: 0.904, within the 0.88-0.92 band. Per visit: 0.879, **missed**: below the 0.88-0.92 band.

### Where it misses (v0.1.0 quantile)

The quantile was fitted on the calibration lesions, so their overall coverage is about 0.90 by construction.

| | Calibration | Test |
|---|---|---|
| Overall, per lesion | 0.904 (n=364) | 0.848 (n=415) |
| Not progressed, per lesion | 0.915 (n=236) | 0.872 (n=258) |
| Progressed, per lesion | 0.883 (n=128) | 0.809 (n=157) |
| Melanoma, changing, per lesion | 0.953 (n=43) | 0.934 (n=61) |
| Melanoma, no visible change, per lesion | 0.167 (n=12) | 0.118 (n=17) |
| Benign, suspicious change, per lesion | 0.959 (n=73) | 0.861 (n=79) |
| Benign, no suspicious change, per lesion | 0.915 (n=236) | 0.872 (n=258) |
| ISIC 2017, per lesion | 0.873 (n=110) | 0.848 (n=415) |
| ISIC 2019, per lesion | 0.922 (n=154) | - |
| ISIC 2020, per lesion | 0.910 (n=100) | - |
| After visit 2, per visit | 0.816 (n=364) | 0.752 (n=415) |
| After visit 3, per visit | 0.931 (n=261) | 0.849 (n=298) |
| After visit 4, per visit | 0.955 (n=176) | 0.916 (n=191) |
| After visit 5, per visit | 0.967 (n=90) | 0.927 (n=96) |

## Item 3. Safety counts with every website check

Old checks → all checks (outline confidence below 0.85 and missing outlines added).

### v0.1.0 model

| Lesions | Total | Specialist | Shortened interval | Routine | No category |
|---|---|---|---|---|---|
| Melanoma, changing | 61 | 45 → 30 | 0 → 0 | 0 → 0 | 16 → 31 |
| Melanoma, no visible change | 17 | 2 → 1 | 2 → 1 | 6 → 5 | 7 → 10 |
| All lesions | 415 | 114 → 78 | 11 → 7 | 184 → 158 | 106 → 172 |

Lesions without a category: 25.5 % → 41.4 %. Weak outline in 93 lesions, missing outline in 1.

### New model (class_conditional conformal sets)

| Lesions | Total | Specialist | Shortened interval | Routine | No category |
|---|---|---|---|---|---|
| Melanoma, changing | 61 | 47 → 32 | 0 → 0 | 0 → 0 | 14 → 29 |
| Melanoma, no visible change | 17 | 3 → 2 | 3 → 2 | 6 → 4 | 5 → 9 |
| All lesions | 415 | 123 → 85 | 15 → 11 | 185 → 159 | 92 → 160 |

Lesions without a category: 22.2 % → 38.6 %. Weak outline in 93 lesions, missing outline in 1.

### Referred only because of the outline, v0.1.0 (66)

| Image | True state | Before | Reason | Lowest confidence |
|---|---|---|---|---|
| ISIC_0000040 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.755 |
| ISIC_0000275 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.826 |
| ISIC_0001126 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.773 |
| ISIC_0003657 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.782 |
| ISIC_0007528 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.785 |
| ISIC_0009875 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.771 |
| ISIC_0009883 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.826 |
| ISIC_0009946 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.670 |
| ISIC_0010054 | melanoma, no visible change | routine_monitoring | outline confidence below 0.85 | 0.809 |
| ISIC_0010060 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.795 |
| ISIC_0010267 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.794 |
| ISIC_0010441 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.597 |
| ISIC_0010562 | benign, suspicious change | shortened_interval | outline confidence below 0.85 | 0.693 |
| ISIC_0010846 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.840 |
| ISIC_0011098 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.829 |
| ISIC_0011164 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.830 |
| ISIC_0011166 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.795 |
| ISIC_0012254 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.818 |
| ISIC_0012274 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.666 |
| ISIC_0012329 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.808 |
| ISIC_0012397 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.787 |
| ISIC_0012473 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.782 |
| ISIC_0012508 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.795 |
| ISIC_0012527 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.844 |
| ISIC_0012662 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.671 |
| ISIC_0012512 | melanoma, no visible change | specialist_referral | outline confidence below 0.85 | 0.796 |
| ISIC_0012746 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.718 |
| ISIC_0012907 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.777 |
| ISIC_0013034 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.744 |
| ISIC_0013128 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.698 |
| ISIC_0013127 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.804 |
| ISIC_0013140 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.611 |
| ISIC_0013150 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.814 |
| ISIC_0013238 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.737 |
| ISIC_0013227 | benign, suspicious change | routine_monitoring | outline confidence below 0.85 | 0.798 |
| ISIC_0013334 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.606 |
| ISIC_0013370 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.825 |
| ISIC_0013310 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.747 |
| ISIC_0013474 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.476 |
| ISIC_0013626 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.834 |
| ISIC_0013595 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.485 |
| ISIC_0013651 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.736 |
| ISIC_0013664 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.590 |
| ISIC_0013644 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.559 |
| ISIC_0013832 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.756 |
| ISIC_0013946 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.705 |
| ISIC_0013986 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.646 |
| ISIC_0014001 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.819 |
| ISIC_0014157 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.652 |
| ISIC_0014108 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.773 |
| ISIC_0014074 | benign, no suspicious change | shortened_interval | outline confidence below 0.85 | 0.800 |
| ISIC_0014337 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.764 |
| ISIC_0014366 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.817 |
| ISIC_0014393 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.813 |
| ISIC_0014433 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.744 |
| ISIC_0014502 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.793 |
| ISIC_0014525 | melanoma, no visible change | shortened_interval | outline confidence below 0.85 | 0.846 |
| ISIC_0014568 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.528 |
| ISIC_0014582 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.671 |
| ISIC_0014576 | benign, no suspicious change | shortened_interval | outline confidence below 0.85 | 0.643 |
| ISIC_0014603 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.682 |
| ISIC_0014605 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.750 |
| ISIC_0014613 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.713 |
| ISIC_0014625 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.717 |
| ISIC_0014635 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.516 |
| ISIC_0014667 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.829 |

Not scored: ISIC_0013207 (fewer than two visits with an outline: the website refers it).

### Referred only because of the outline, new model (68)

| Image | True state | Before | Reason | Lowest confidence |
|---|---|---|---|---|
| ISIC_0000040 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.755 |
| ISIC_0000275 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.826 |
| ISIC_0000412 | melanoma, no visible change | shortened_interval | outline confidence below 0.85 | 0.829 |
| ISIC_0001126 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.773 |
| ISIC_0003657 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.782 |
| ISIC_0007528 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.785 |
| ISIC_0009875 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.771 |
| ISIC_0009883 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.826 |
| ISIC_0009946 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.670 |
| ISIC_0010054 | melanoma, no visible change | routine_monitoring | outline confidence below 0.85 | 0.809 |
| ISIC_0010060 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.795 |
| ISIC_0010267 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.794 |
| ISIC_0010441 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.597 |
| ISIC_0010562 | benign, suspicious change | shortened_interval | outline confidence below 0.85 | 0.693 |
| ISIC_0011098 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.829 |
| ISIC_0011164 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.830 |
| ISIC_0011166 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.795 |
| ISIC_0012254 | benign, no suspicious change | shortened_interval | outline confidence below 0.85 | 0.818 |
| ISIC_0012274 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.666 |
| ISIC_0012329 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.808 |
| ISIC_0012397 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.787 |
| ISIC_0012473 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.782 |
| ISIC_0012508 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.795 |
| ISIC_0012527 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.844 |
| ISIC_0012662 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.671 |
| ISIC_0012512 | melanoma, no visible change | specialist_referral | outline confidence below 0.85 | 0.796 |
| ISIC_0012746 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.718 |
| ISIC_0012907 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.777 |
| ISIC_0013000 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.718 |
| ISIC_0013034 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.744 |
| ISIC_0013128 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.698 |
| ISIC_0013127 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.804 |
| ISIC_0013134 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.610 |
| ISIC_0013140 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.611 |
| ISIC_0013150 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.814 |
| ISIC_0013238 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.737 |
| ISIC_0013227 | benign, suspicious change | routine_monitoring | outline confidence below 0.85 | 0.798 |
| ISIC_0013334 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.606 |
| ISIC_0013370 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.825 |
| ISIC_0013310 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.747 |
| ISIC_0013474 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.476 |
| ISIC_0013626 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.834 |
| ISIC_0013595 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.485 |
| ISIC_0013651 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.736 |
| ISIC_0013664 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.590 |
| ISIC_0013644 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.559 |
| ISIC_0013832 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.756 |
| ISIC_0013946 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.705 |
| ISIC_0013986 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.646 |
| ISIC_0014001 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.819 |
| ISIC_0014073 | benign, no suspicious change | shortened_interval | outline confidence below 0.85 | 0.822 |
| ISIC_0014157 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.652 |
| ISIC_0014108 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.773 |
| ISIC_0014337 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.764 |
| ISIC_0014366 | melanoma, changing | specialist_referral | outline confidence below 0.85 | 0.817 |
| ISIC_0014393 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.813 |
| ISIC_0014433 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.744 |
| ISIC_0014502 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.793 |
| ISIC_0014525 | melanoma, no visible change | routine_monitoring | outline confidence below 0.85 | 0.846 |
| ISIC_0014568 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.528 |
| ISIC_0014582 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.671 |
| ISIC_0014576 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.643 |
| ISIC_0014603 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.682 |
| ISIC_0014605 | benign, suspicious change | specialist_referral | outline confidence below 0.85 | 0.750 |
| ISIC_0014612 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.581 |
| ISIC_0014613 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.713 |
| ISIC_0014625 | benign, no suspicious change | routine_monitoring | outline confidence below 0.85 | 0.717 |
| ISIC_0014635 | benign, no suspicious change | specialist_referral | outline confidence below 0.85 | 0.516 |

Not scored: ISIC_0013207 (fewer than two visits with an outline: the website refers it).

## Item 4. Single-visit cut-offs, frozen before the test run

Main: the rule of t2 (95 % of validation lesions that did not progress stay below it). Second: the rule of t1 (95 % of validation lesions that progressed reach it). Rules: `training/sequence/paper_v2/choose.py`, `single_visit()`.

| Metric | v0.1.0 main | New main | v0.1.0 second | New second |
|---|---|---|---|---|
| AUROC | 0.684 | 0.684 | 0.684 | 0.684 |
| AUPRC | 0.585 | 0.585 | 0.585 | 0.585 |
| Brier score | 0.217 | 0.216 | 0.217 | 0.216 |
| Calibration error | 0.060 | 0.054 | 0.060 | 0.054 |
| Sensitivity | 0.287 | 0.318 | 0.987 | 0.987 |
| Specificity | 0.903 | 0.876 | 0.089 | 0.089 |
| Precision | 0.643 | 0.610 | 0.397 | 0.397 |
| F1 | 0.396 | 0.418 | 0.567 | 0.567 |
| Cut-off | 0.4035 | 0.4093 | 0.1953 | 0.1897 |

## Environment

`D:/ml-venv`, Python 3.11.9, Windows-10-10.0.26300-SP0, numpy 2.2.6, scipy 1.14.1, scikit-learn 1.5.2, scikit-image 0.24.0, shap not installed, pandas 2.2.3, torch 2.15.0+cpu, onnxruntime 1.20.1, opencv-python-headless 4.10.0.84.

## Limitations and things not done

- The follow-up visits are simulated; only the latest photo of each lesion is real.
- The v0.1.0 results on these test lesions were known before this work started. The v2 choices did not use them, but the test set is not untouched.
- The single-visit IMAGE model (EfficientNet-B3) and the U-Net were not retrained: that needs the Colab GPU and the full image sets. Only the calibration and cut-offs of the single-visit score were redone. The growth rule has nothing to train.
- ISIC lesion and patient ids exist for only part of the ISIC 2017 images, and picture matching finds the same lesion only when details agree, so some overlap may remain.
- The ISIC 2019/2020 images the classifier trained on were compared with the test set through archive ids only, not by picture.
- Outline confidence uses the website's 8 views; the stored outlines and measurements of the simulated visits use 1 view, as in v0.1.0.
- Per-visit coverage counts several visits of one lesion, which are not independent; conformal guarantees hold per lesion only.
- The website itself still runs v0.1.0 with marginal sets; nothing in the website was changed.
