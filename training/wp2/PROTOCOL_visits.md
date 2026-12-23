# WP2 addendum protocol: does v3 stage 1 lean on the number of visits?

Written 23 Dec 2026, before this analysis was run. Branch `wp2-clinical`.

**Why.** SHAP of the frozen v3 stage 1 (WP2) ranks `n_visits` first, at twice the next feature: fewer visits raise
the score. Melanomas are excised, so their series end early. If stage 1 relies on that, part of its accuracy comes
from the follow-up schedule, not from lesion change.

**Data.** Pool C only: the 6,648 scored v3 training lesions, 40 melanomas. No calibration or test lesion is read, and
nothing in v3 is changed.

**Three feature sets:**

| Set | Features |
|---|---|
| (a) | `FEAT34`, as v3 uses it |
| (b) | `FEAT34` without `n_visits` (33 features) |
| (c) | `FEAT34` without `n_visits` and `months` (32 features) |

**Method.** Each set gets the same treatment as v3 stage 1 and WP2:
- the v3 grid (`training/v3/train.py` `GRID`, `make()`);
- 3 × 5 patient-grouped folds (Vyshnavi's `folds()`, seeds 0-2);
- the pooled out-of-fold AUROC, averaged over the repeats;
- the same choice and tie-break rule.

Set (a) must reproduce `training/v3/cv_stage1.csv`.

**Reported, for the chosen setting of each set and also at the frozen v3 setting:**
- the pooled AUROC;
- the AUROC within MSK (457 lesions, 30 melanomas) and within ViDIR (1,453 lesions, 8 melanomas);
- the paired difference against (a), pooled and within MSK, with 95 % intervals from 2,000 patient-bootstrap
  resamples (seed 0).

UQ has 2 melanomas, so it gets counts only.

**Reading.** This is descriptive, with no decision rule.
- A clear drop from (a) to (b) or (c) means stage 1 leans on the follow-up schedule. The v3 paper then has to say so.
- No drop means the visit count is not what carries stage 1.

Either way, v3 stays frozen as it is.

**Output.** `results/wp2_2026-12-23/visits_ablation/`. Run unattended by `training/overnight/run_overnight.ps1`.
