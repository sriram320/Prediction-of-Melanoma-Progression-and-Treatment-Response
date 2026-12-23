# WP3 results: 3D-TBP lesion characteristics (SLICE-3D)

Protocol: `training/wp3/PROTOCOL.md`. Cross-validation on training patients only; held-out patients were not read.

- Data: 401,059 lesions, 1,042 patients, 393 malignant (157 melanoma).
- Training patients: 835 (312,543 lesions, 314 malignant, 133 melanoma). Held out: 207 patients (88,516 lesions).
- Licences: CC-BY 188,812, CC-BY-NC 183,582, CC-0 28,665.
- Attribution: Memorial Sloan Kettering Cancer Center (129,068); Department of Dermatology, Hospital Clínic de Barcelona (105,724); University Hospital of Basel (65,218); Frazer Institute, The University of Queensland, Dermatology Research Centre (51,768); ACEMID MIA (28,665); ViDIR Group, Department of Dermatology, Medical University of Vienna (12,640); Department of Dermatology, University of Athens, Andreas Syggros Hospital of Skin and Venereal Diseases, Alexander Stratigos, Konstantinos Liopyris (7,976).

## Model A (3D-TBP measurements, age, sex, body site)

- Chosen: boosting {'max_depth': 3, 'max_iter': 200}. Cross-validation AUROC 0.9325, pAUC above 80 % TPR 0.1473, AUPRC 0.0582. Melanoma against benign: AUROC 0.9126.
- Columns (41): `tbp_lv_A`, `tbp_lv_Aext`, `tbp_lv_B`, `tbp_lv_Bext`, `tbp_lv_C`, `tbp_lv_Cext`, `tbp_lv_H`, `tbp_lv_Hext`, `tbp_lv_L`, `tbp_lv_Lext`, `tbp_lv_areaMM2`, `tbp_lv_area_perim_ratio`, `tbp_lv_color_std_mean`, `tbp_lv_deltaA`, `tbp_lv_deltaB`, `tbp_lv_deltaL`, `tbp_lv_deltaLB`, `tbp_lv_deltaLBnorm`, `tbp_lv_eccentricity`, `tbp_lv_minorAxisMM`, `tbp_lv_norm_border`, `tbp_lv_norm_color`, `tbp_lv_perimeterMM`, `tbp_lv_radial_color_std_max`, `tbp_lv_stdL`, `tbp_lv_stdLExt`, `tbp_lv_symm_2axis`, `tbp_lv_symm_2axis_angle`, `tbp_lv_x`, `tbp_lv_y`, `tbp_lv_z`, `clin_size_long_diam_mm`, `age`, `sex_male`, `site_anterior_torso`, `site_head_neck`, `site_lower_extremity`, `site_posterior_torso`, `site_upper_extremity`, `site_missing`, `tile_xp`.

| Body site | Lesions | Malignant | AUROC |
|---|---|---|---|
| anterior torso | 67,097 | 69 | 0.919 |
| head/neck | 9,310 | 63 | 0.891 |
| lower extremity | 80,808 | 54 | 0.932 |
| missing | 5,346 | 0 | counts only |
| posterior torso | 94,587 | 82 | 0.929 |
| upper extremity | 55,395 | 46 | 0.923 |

Shortcut check: source alone AUROC 0.5811.

| Source | Lesions | Malignant | Model A AUROC |
|---|---|---|---|
| ACEMID MIA | 22,968 | 27 | 0.881 |
| Department of Dermatology, Hospital Clínic de Barcelona | 78,289 | 61 | 0.95 |
| Department of Dermatology, University of Athens, Andreas Syggros Hospital of Skin and Venereal Diseases, Alexander Stratigos, Konstantinos Liopyris | 7,402 | 6 | 0.842 |
| Frazer Institute, The University of Queensland, Dermatology Research Centre | 40,346 | 56 | 0.936 |
| Memorial Sloan Kettering Cancer Center | 98,792 | 144 | 0.942 |
| University Hospital of Basel | 55,232 | 13 | 0.867 |
| ViDIR Group, Department of Dermatology, Medical University of Vienna | 9,514 | 7 | 0.956 |

## Model B (Model A + image classifier)

- Subset: 30,314 lesions (314 malignant); classifier errors 0.
- AUROC: A 0.9342, B 0.9336; **B − A -0.0006 (-0.0030 to +0.0016)**.
- pAUC80: A 0.1489, B 0.1475. Classifier probability alone: AUROC 0.5047.
- Median out-of-distribution distance 11.30; 0.8% of tiles are above v2's unfamiliar-image limit.

## SHAP for Model A

- 5,314 training lesions (314 malignant), in-sample; scale log-odds; base value -2.7722.
- Checks: local accuracy 3.3e-14; brute force 2.0816681711721685e-17; passed: True.

Ten features with the largest mean |SHAP|:

1. `tbp_lv_H` 0.4260
2. `tbp_lv_y` 0.3361
3. `tbp_lv_deltaB` 0.3178
4. `age` 0.2591
5. `tbp_lv_minorAxisMM` 0.2517
6. `clin_size_long_diam_mm` 0.2385
7. `tbp_lv_stdLExt` 0.1943
8. `tbp_lv_z` 0.1816
9. `tbp_lv_deltaA` 0.1672
10. `tbp_lv_x` 0.1584

Limits: one cross-validation repeat; cross-validation is not a held-out evaluation; Model B applies a dermoscopy
classifier to non-dermoscopic tiles.
