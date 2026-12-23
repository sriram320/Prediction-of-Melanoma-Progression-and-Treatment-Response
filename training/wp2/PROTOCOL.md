# WP2 protocol: clinical inputs and SHAP for stage 1

Status: written 23 Dec 2026 on branch `wp2-clinical` (from `v3-full-system` at 71696fe), **before any WP2 model was
fitted**. Only pool C was profiled (counts below). No calibration or test lesion was read for steps 1-5.

## Scope and rules

- **Question:** do age, sex and body site improve stage 1 (the 34 classifier-free change features of v3)?
- **Data for the comparison:** pool C only, the v3 training set: 6,682 lesions, of which 6,648 are scored (2+ visits
  with a lesion found), 40 melanomas, 600 patients.
- **Not used:** calibration lesions in steps 1-5, and the test lesions at all. They are not read, scored or used for
  anything in WP2.
- **Unchanged:** v2, v3, `training/v3/frozen.json`, the v3 model files, the website and `vyshnavi/`. WP2 code and
  results are new files under `training/wp2/` and `results/wp2_2026-12-23/`.
- **Adoption:** a positive result does **not** put clinical inputs into v3. Doing that means a new model version with
  its own freeze, and the v3 test set has already been used. The user decides.
- Nothing is pushed.

## 1. Clinical inputs (7 columns)

Each value comes from the ISIC metadata of the lesion's **last** image used by v3. Age changes across visits in
1,347 pool C lesions, because it is binned; sex and body site never change within a lesion.

| Column | Definition | Missing in pool C |
|---|---|---|
| `age` | `age_approx` (ISIC 5-year bins), years | 0.3 %, left as missing (NaN) |
| `sex_male` | 1 male, 0 female | 0.3 %, left as missing (NaN) |
| `site_head_neck`, `site_upper_extremity`, `site_lower_extremity`, `site_trunk` | 1 if `anatom_site_1` is that site, else 0 | 15.1 % |
| `site_missing` | 1 if `anatom_site_1` is missing, else 0 | (the marker itself) |

- **How models handle missing values:** the forest and boosting models route NaN natively. The logistic model uses
  the v3 pipeline unchanged: median imputation plus a missing-value indicator, then scaling.
- **Not used:**
  - Fitzpatrick skin type: 99.9 % missing.
  - Personal and family melanoma history: not requested, and 30 % missing.
  - Lesion diameter: 97.6 % missing.
  - Every other metadata field.
- **Feature sets:** `FEAT34` (v3 stage 1) and `FEAT41` = `FEAT34` + the 7 clinical columns.

## 2. Cross-validation (identical to v3 stage 1)

- **Folds:** 3 × 5 patient-grouped folds from Vyshnavi's `folds()` (seeds 0, 1, 2; melanoma patients spread evenly).
  The folds depend only on patients and labels, so they are the same for both feature sets.
- **Models:** the same grid and model builders as `training/v3/train.py` (`GRID`, `make()`), imported, not copied:
  - logistic: 7 settings;
  - boosting: 24 settings;
  - forest: 12 settings;
  - all with `class_weight="balanced"` and fit seed 0.
- **Criterion:** pooled out-of-fold AUROC per repeat, averaged over the 3 repeats.
- **Choice of setting:** the same rule as v3. Take the best family; on a tie within 0.005, prefer logistic, then
  boosting, then forest. Each feature set gets its own choice.
- **Reproduction check:** the `FEAT34` run must reproduce `training/v3/cv_stage1.csv` to within 1e-9 for every
  setting. If it does not, stop and report before going on.

## 3. Primary comparison and decision rule (fixed now)

- **Statistic:** Δ = mean over the 3 repeats of (pooled OOF AUROC of the chosen `FEAT41` model − pooled OOF AUROC of
  the chosen `FEAT34` model).
- **Interval:** 2,000 patient-bootstrap resamples of the 600 pool C patients (seed 0), with the same resample used for
  all three repeats and both models. Percentile 95 % interval.
- **Decision:**
  - Clinical data **helps** only if the lower end of the 95 % interval is above zero.
  - Otherwise the report says **clinical data was not shown to improve stage 1**.
  - No other criterion overrides this rule.
- **Sensitivity analysis, reported but not used for the decision:** the same Δ with both arms at the frozen v3 setting
  (forest, `max_depth` 6, `min_samples_leaf` 20, `max_features` 0.3). This removes the optimism from choosing a grid
  setting on the same folds.
- **Expected precision:** with 40 melanomas from 34 patients, the interval will be wide. A small true gain can easily
  go undetected.

## 4. Shortcut checks (reported; they do not change the decision)

Pool C comes from three sources, and their melanoma rates differ a lot:

| Source | Lesions | Melanomas (patients) | Body site missing | Notes |
|---|---|---|---|---|
| Memorial Sloan Kettering (MSK) | 459 | 30 (26) | 4 % | |
| University of Queensland (UQ) | 4,770 | 2 (2) | 3 % | |
| ViDIR, Vienna | 1,453 | 8 (6) | 58 % | No lesion recorded on the trunk |

So source alone can predict melanoma, and the clinical columns, especially `site_missing` and site, partly encode
source. Checks, all on pool C with the same folds:

1. **Source alone:** logistic model on 3 source indicators. CV AUROC with a patient-bootstrap interval.
2. **Clinical alone:** the 7 clinical columns, with logistic (C = 1) and with the forest at the v3 setting. CV AUROC.
3. **Clinical columns → source:** multinomial logistic. CV accuracy against always guessing the largest source
   (UQ, 71.4 %), and one-vs-rest AUROC per source.
4. **Change features → source:** the same as check 3 with `FEAT34`, to see whether the existing v3 stage 1 can
   recognise the source.
5. **By source:** OOF AUROC of both chosen models within MSK and ViDIR, with the counts.
   - Within MSK, also Δ with a patient-bootstrap interval.
   - UQ has 2 melanomas, so it gets counts only, and its AUROC is not interpreted.
6. **Site by source table:** the table above, in full.

**Reading rule, fixed now.**

- **"Seen within MSK" (amendment of 23 Dec 2026, made before any WP2 model was fitted):** the paired AUROC
  difference within MSK is above zero. It is computed as in section 3, restricted to MSK lesions: the mean over the 3
  repeats of (`FEAT41` − `FEAT34`) AUROC on the MSK lesions' out-of-fold scores. Its 95 % interval comes from 2,000
  resamples of the 196 MSK patients (seed 0) and is always reported next to it.
- **"Close" (fixed now, so the rule has no judgement left in it):** the clinical-alone CV AUROC (logistic) is at least
  the source-alone CV AUROC minus 0.05.
- **The rule:** suppose clinical data "helps" by the rule in section 3, but it is not seen within MSK, or the
  clinical-alone AUROC is close to the source-alone AUROC. Then the report says the gain may come from source rather
  than from the patient. It does not withdraw the decision.

## 5. SHAP for the chosen stage 1 model

- **Which model:**
  - If clinical data was not shown to help: the **frozen v3 stage 1**, the 5 member files in `training/data/v3/model/`,
    read-only. The explanation is the mean of the 5 members' SHAP values, which is the SHAP of the mean.
  - If it helps: the chosen `FEAT41` model refitted as 5 patient-bootstrap members on pool C, seeds 0-4, exactly as
    v3. This is for explanation only; it is not frozen into v3.
- **Node weights:** path-dependent TreeSHAP needs each node's training weight, which the frozen JSON files do not
  store. The 5 members are refitted in memory with the v3 recipe (same rows, same patient-bootstrap seeds 0-4, same
  setting and fit seeds). The refit is used only if its JSON export is **identical** to the frozen file; otherwise the
  run stops. Node weights are scikit-learn's `weighted_n_node_samples`, as the shap library uses. Nothing is written
  over the frozen files.
- **Method:** exact path-dependent TreeSHAP (Lundberg et al., 2018, "Consistent individualized feature attribution
  for tree ensembles") on the exported JSON trees.
  - It is written in numpy in `training/wp2/treeshap.py`, so **no new package is installed**.
  - The output is on the model's probability scale: a forest is the mean of its trees' leaf probabilities.
  - If the chosen model is logistic, the exact linear SHAP is used instead: coefficient × (scaled value − mean).
- **Checks before any plot:**
  - Local accuracy: base value + Σ SHAP = model probability, to within 1e-9, for every lesion explained.
  - Brute force: on 3 trees × 5 lesions, the exact Shapley values of the same value function by enumerating every
    subset of the features each tree uses must agree to within 1e-12.
- **Lesions explained:** the 3,101 scored calibration lesions (22 melanomas). Stage 1 never saw them. They are read
  only for this step, after steps 1-4 are finished, and nothing is fitted or chosen on them.
- **Summary plot:**
  - a dot plot of SHAP value against feature value for the 15 features with the largest mean |SHAP|;
  - a bar chart of mean |SHAP|.
- **Three examples (fixed now):**
  1. the calibration melanoma with the **highest** stage-1 score;
  2. the calibration melanoma with the **lowest** stage-1 score (the hardest miss);
  3. the benign calibration lesion with the **highest** stage-1 score (the worst false alarm).

  Each gets a bar chart of its 10 largest SHAP values, with the feature values. No lesion photos are shown or
  committed.
- **Figures:** matplotlib (already installed); 300 dpi PNG and SVG; colour-blind-safe colours.

## 6. Outputs and run time

- **Code:** `training/wp2/{clinical.py, compare.py, treeshap.py, run_wp2.ps1}`.
- **Results:** `results/wp2_2026-12-23/{results.json, results.md, cv_feat34.csv, cv_feat41.csv, figures/}`, committed
  on `wp2-clinical` and not pushed.
- **Runner:** a visible PowerShell window with a progress line every 10 s, a log in `training/data/logs/`, and
  keep-awake while it runs.
- **Estimated run time:**
  - cross-validation: about 10 minutes (2 × 43 settings × 15 fits; v3's grid took about 4 minutes);
  - shortcut checks: about 1 minute;
  - SHAP for 3,101 lesions × 1,500 trees, vectorised over lesions: about 5-15 minutes.
