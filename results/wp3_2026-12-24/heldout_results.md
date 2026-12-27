# WP3 held-out test: Model A, scored once

Protocol: `training/wp3/PROTOCOL_test.md`. Model and cut-off frozen in `training/wp3/frozen_model_A.json` before scoring.

Held out: 207 patients, 88,516 lesions, 79 malignant (24 melanoma), 88,437 benign. Cut-off 0.1679 (90% sensitivity on training out-of-fold scores (5 patient folds, seed 0)).

| Metric | Value | 95 % interval (patient bootstrap) |
|---|---|---|
| AUROC, malignant vs benign | 0.9310 | 0.9007 to 0.9559 |
| pAUC above 80 % sensitivity (ISIC 2024 metric) | 0.1497 | 0.1261 to 0.1709 |
| AUPRC | 0.0278 | 0.0158 to 0.0545 |
| Sensitivity at the cut-off, malignant | 0.8861 | 0.8108 to 0.9530 |
| Specificity at the cut-off, benign | 0.7786 | 0.7517 to 0.8028 |
| AUROC, melanoma vs benign | 0.9304 | 0.8656 to 0.9731 |
| Sensitivity at the cut-off, melanoma | 0.9167 | 0.7826 to 1.0000 |

By body site (AUROC only where 5 or more malignant lesions):

| Site | Lesions | Malignant | AUROC | Specificity at cut-off |
|---|---|---|---|---|
| anterior torso | 20673 | 13 | 0.963 | 0.73 |
| head/neck | 2736 | 15 | 0.812 | 0.431 |
| lower extremity | 22220 | 19 | 0.936 | 0.833 |
| missing | 410 | 0 | counts only | 0.912 |
| posterior torso | 27315 | 21 | 0.902 | 0.778 |
| upper extremity | 15162 | 11 | 0.982 | 0.826 |

By source (attribution):

| Source | Lesions | Malignant | AUROC | Specificity at cut-off |
|---|---|---|---|---|
| ACEMID MIA | 5697 | 6 | 0.939 | 0.822 |
| Department of Dermatology, Hospital Clínic de Barcelona | 27435 | 11 | 0.89 | 0.816 |
| Department of Dermatology, University of Athens, Andreas Syggros Hospital of Skin and Venereal Diseases, Alexander Stratigos, Konstantinos Liopyris | 574 | 0 | counts only | 0.855 |
| Frazer Institute, The University of Queensland, Dermatology Research Centre | 11422 | 25 | 0.907 | 0.748 |
| Memorial Sloan Kettering Cancer Center | 30276 | 30 | 0.949 | 0.719 |
| University Hospital of Basel | 9986 | 0 | counts only | 0.849 |
| ViDIR Group, Department of Dermatology, Medical University of Vienna | 3126 | 7 | 0.967 | 0.819 |
