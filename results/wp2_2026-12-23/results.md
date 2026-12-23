# WP2 results: clinical inputs and SHAP for stage 1

Protocol: `training/wp2/PROTOCOL.md`. Pool C only for the comparison and the shortcut checks; SHAP is computed on
the scored calibration lesions. No test lesion was read. Intervals are 95 % patient bootstrap (2,000 resamples).

## Data

- Pool C: 6,648 scored lesions, 40 melanomas (34 patients), 599 patients.
- Missing: age 0.3%, sex 0.3%, body site 15.1%.
- The cross-validation without clinical inputs reproduces `training/v3/cv_stage1.csv` for all 43 settings (largest difference 0.0e+00).

## Decision

- Chosen without clinical inputs: forest ({'max_depth': 6, 'min_samples_leaf': 20, 'max_features': 0.3}), CV AUROC 0.8803.
- Chosen with clinical inputs: forest ({'max_depth': 6, 'min_samples_leaf': 5, 'max_features': 0.3}), CV AUROC 0.8813.
- **Paired difference (with minus without): +0.0010 (-0.015 to +0.015).**
- **Decision: clinical data was not shown to improve stage 1.** Rule: clinical data helps only if the lower end of the 95 % interval is above zero.
- Both at the frozen v3 setting (not used for the decision): -0.0014 (-0.018 to +0.013).

## Shortcut checks (image source)

| Check | Result |
|---|---|
| Source alone, AUROC | 0.888 (0.824-0.940) |
| Clinical alone (logistic), AUROC | 0.684 (0.572-0.789) |
| Clinical alone (forest, v3 setting), AUROC | 0.653 |
| Clinical inputs predict source | accuracy 0.817 (largest source alone 0.713); one-vs-rest AUROC MSK 0.620, UQ 0.794, ViDIR 0.892 |
| Change features predict source | accuracy 0.915 (largest source alone 0.713); one-vs-rest AUROC MSK 0.915, UQ 0.977, ViDIR 0.987 |

| Source | Lesions | Melanomas (patients) | AUROC without | AUROC with |
|---|---|---|---|---|
| MSK | 457 | 30 (26) | 0.759 | 0.789 |
| UQ | 4,738 | 2 (2) | not interpreted | not interpreted |
| ViDIR | 1,453 | 8 (6) | 0.657 | 0.688 |

- Within MSK, paired difference +0.0292 (-0.001 to +0.059); seen within MSK: yes.
- Clinical-alone AUROC within 0.05 of source-alone: no.
- Reading rule (section 4): gain may come from source rather than the patient: no.

Body site by source (pool C scored lesions):

| Source | Head and neck | Lower extremity | Trunk | Upper extremity | missing |
|---|---|---|---|---|---|
| MSK | 49 | 97 | 241 | 51 | 19 |
| UQ | 371 | 1,115 | 2,260 | 841 | 151 |
| ViDIR | 22 | 417 | 0 | 178 | 836 |

## SHAP

- Model explained: frozen v3 stage 1 (5 members, read-only); forest ({'max_depth': 6, 'min_samples_leaf': 20, 'max_features': 0.3}). Scale: probability.
- 3,101 scored calibration lesions (22 melanomas). Base value 0.4968.
- Checks: local accuracy 4.4e-16; brute force on 3 trees x 5 lesions 1.1e-16.
- Figures: `figures/shap_summary`, `figures/shap_mean_abs`, `figures/shap_example_*` (PNG 300 dpi and SVG).

Ten features with the largest mean |SHAP|:

1. `n_visits` 0.0946
2. `chg_pattern_change` 0.0500
3. `chg_align_ncc` 0.0457
4. `d_L_std` 0.0400
5. `last_asymmetry` 0.0348
6. `last_lbp_entropy` 0.0308
7. `d_lbp_entropy` 0.0297
8. `chg_pattern_max_step` 0.0201
9. `last_dark_frac` 0.0200
10. `d_dark_frac` 0.0166

Examples (fixed in the protocol):

- **highest scored melanoma**: IL_7149631, score 0.7129; largest: `n_visits` +0.0640, `chg_pattern_change` +0.0631, `last_lbp_entropy` +0.0506.
- **lowest scored melanoma**: IL_0116707, score 0.0295; largest: `n_visits` -0.2476, `d_lbp_entropy` -0.0670, `last_lbp_entropy` -0.0537.
- **highest scored benign**: IL_6363122, score 0.6929; largest: `chg_pattern_change` +0.0654, `n_visits` +0.0626, `last_lbp_entropy` +0.0441.

## Limits

- 40 melanomas from 34 patients, 30 of them from one source (MSK): every interval is wide.
- The comparison uses grid settings chosen on the same folds, which flatters both arms; the fixed-setting
  comparison avoids that.
- SHAP explains the model, not the biology: a feature can carry weight because it marks the image source.
