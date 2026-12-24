# Overnight run, 23-24 December 2026

Finished 2026-12-24 08:31. Nothing was pushed. Log: `training/data/logs/overnight_20261224_083156.log`.

| Step | Branch | Status | Minutes | Note |
|---|---|---|---|---|
| 1_wp2_finish | wp2-clinical | done | 0.0 | WP2 had already finished and was committed (5a47fd4 WP2 results: stage 1 with and without age, sex and body site (pool C cross-validation), shortcut checks by image source, and exact TreeSHAP of the frozen v3 stage 1 on the calibration lesions) |
| 2_wp3_slice3d | wp3-3dtbp | done | 70.5 | finished; committed c5da6b6 |
| 3_wp4_flags | wp4-flags | done | 0.1 | finished; committed 9c57005 |
| 4_milk10k_padufes | datasets-audit | done | 7.3 | finished; committed d8a70fc |
| 5_scin | datasets-audit | done | 55.9 | finished; committed eb593d7 |
| 6_wp2_visits | wp2-clinical | done | 10.5 | finished; committed 559e902 |

## Main numbers

- **WP3 Model A** (boosting): CV AUROC 0.9325, pAUC80 0.1473, melanoma vs benign 0.9126.
- **WP3 Model B − A**: -0.0006 (-0.0030 to +0.0016) on 30,314 lesions.
- **WP4 flags** (calibration, any flag): benign 19.1%, melanoma 18.2% (3,101 pairs, 22 melanomas).
  - enlargement: benign 8.5% (261/3079), melanoma 1/22
  - asymmetric_growth: benign 5.7% (176/3079), melanoma 1/22
  - border_irregularity: benign 5.5% (170/3079), melanoma 0/22
  - new_colour: benign 0.5% (16/3079), melanoma 0/22
  - blue_grey_area: benign 0.8% (24/3079), melanoma 1/22
  - darkening: benign 5.4% (166/3079), melanoma 1/22
- **MILK10k**: 10,480 images; image IDs shared with (v3 serial images 0; ISIC 2019 training (image classifier) 0; ISIC 2020 training (image classifier) 0; SLICE-3D (WP3) 0); byte-identical files shared with the v3 serial images: 0.
- **PAD_UFES_20**: 2,298 images; image IDs shared with (v3 serial images 0; ISIC 2019 training (image classifier) 0; ISIC 2020 training (image classifier) 0; SLICE-3D (WP3) 0; MILK10k 0); byte-identical files shared with the v3 serial images: 0.
- **SCIN**: 10,379 images; byte-identical files shared with the v3 serial images: 0, with MILK10k: 0, with PAD-UFES-20: 0. SCIN has no ISIC IDs, so ID overlap cannot be checked.
- **Stage 1 a_as_is**: pooled CV AUROC 0.8803, MSK 0.759, ViDIR 0.657.
- **Stage 1 b_without_n_visits**: pooled CV AUROC 0.8277, MSK 0.732, ViDIR 0.624.
- **Stage 1 c_without_n_visits_months**: pooled CV AUROC 0.8209, MSK 0.745, ViDIR 0.661.

## Disk

- Free on D: at the start 115.9 GB, at the end 115.9 GB.
- New data (git-ignored): `training/data/wp3` 1.20 GB, `training/data/datasets` 12.25 GB, `training/data/overnight` 0.00 GB.

## Resume

From `D:\MAJOR__PROJECT_WEB_DEV` in PowerShell (finished steps are skipped):

```powershell
powershell -NoExit -ExecutionPolicy Bypass -File training\overnight\run_overnight.ps1
```
