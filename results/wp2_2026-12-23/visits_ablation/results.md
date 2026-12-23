# Stage 1 without the visit count (pool C cross-validation)

Protocol: `training/wp2/PROTOCOL_visits.md`. Intervals: 95 % patient bootstrap. No calibration or test lesion read.

Set (a) reproduces `training/v3/cv_stage1.csv`: largest difference 0.0e+00.

| Set | Chosen model | Pooled AUROC | MSK | ViDIR | Pooled, v3 setting | MSK, v3 setting |
|---|---|---|---|---|---|---|
| a_as_is | forest {'max_depth': 6, 'min_samples_leaf': 20, 'max_features': 0.3} | 0.880 | 0.759 | 0.657 | 0.880 | 0.759 |
| b_without_n_visits | forest {'max_depth': None, 'min_samples_leaf': 20, 'max_features': 'sqrt'} | 0.828 | 0.732 | 0.624 | 0.818 | 0.742 |
| c_without_n_visits_months | forest {'max_depth': 6, 'min_samples_leaf': 5, 'max_features': 'sqrt'} | 0.821 | 0.745 | 0.661 | 0.808 | 0.736 |

Paired difference against (a):

| Set | Chosen, pooled | Chosen, MSK | v3 setting, pooled | v3 setting, MSK |
|---|---|---|---|---|
| b_without_n_visits | -0.053 (-0.080 to -0.027) | -0.028 (-0.063 to +0.010) | -0.062 (-0.085 to -0.042) | -0.018 (-0.040 to +0.003) |
| c_without_n_visits_months | -0.059 (-0.083 to -0.037) | -0.014 (-0.036 to +0.007) | -0.073 (-0.100 to -0.047) | -0.023 (-0.048 to -0.001) |

Counts: MSK 457 lesions, 30 melanomas; UQ 4,738 lesions, 2 melanomas; ViDIR 1,453 lesions, 8 melanomas.
