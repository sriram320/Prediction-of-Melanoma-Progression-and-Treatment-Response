# Phase-I modelling facts (gradient-boosted risk model)

Checked on 13 December 2026 against everything in this project (`D:\MAJOR__PROJECT_WEB_DEV`).

## Read this first: where the numbers come from

- **The Phase-I pipeline's code and saved results are not in this project.**
  - The model is described as "one Python pipeline of seven modules", built with Python 3.13, scikit-learn 1.9 and SHAP 0.54 (W14 p.1, p.3).
  - This repository holds the web platform (`backend/`, `frontend/`, `ml_service/`) and the Week 5–9 / Colab training code (`training/`). None of it contains a gradient-boosting model, the 400-patient generator or any of its result files.
  - A search of all `.py/.ipynb/.json/.csv/.md` files on drive D: for `GradientBoostingClassifier`, `HistGradientBoosting`, `change_flags` and `risk_velocity` found nothing.
- **The only project source is Aaditya Rajvinod's report** `Week 14 - Consolidation and Phase-I Implementation.pdf` (repo root, untracked; dated 23 Nov 2026). Below it is cited as **W14 p.N** (PDF page N). It is a written report, not code, so there are no line numbers.
- **Nothing could be "newly computed".** Re-running the evaluation needs the pipeline code, which is not here. Every item the report does not state is marked **not in project**. Values obtained by arithmetic on reported numbers are marked **derived**.
- **Do not mix up the other reports:**
  - `Week 13 Report.pdf` describes an *earlier, different* prototype: JavaScript, a 10-member logistic-regression ensemble, 640 two-visit lesion pairs, 400 train / 240 held-out, AUC 0.949, thresholds 14.5% / 32.1%. None of its numbers apply to the 400-patient model.
  - `Week 12.docx` is a test plan whose result tables are illustrative placeholders.

---

## 1. Cohort and evaluation

| Item | Value | Source |
|---|---|---|
| Patients | 400 (surveillance cohort), aged 18–80, Fitzpatrick I–VI | W14 p.10 |
| Lesions | 400: one lesion per patient | W14 p.14 ("One lesion per patient"); p.10 |
| Lesion types | 167 common, 81 atypical, 58 benign growing, 94 progressing | W14 p.10 |
| Visits | 2,815 over up to 24 months; about 3-monthly with jitter; 10% missed | W14 p.10 |
| Labelled visits used for training and evaluation | 2,251, of which 112 positive (5%) | W14 p.11, p.1 |
| Progressions (clinically recognised events) | 92 | W14 p.10, p.11 |
| Lesions counted as stable/benign in the early-warning analysis | 308 (= 400 − 92) | W14 p.11–12; **derived** |

- **Open inconsistency:** the generator has **94 progressing** lesions but there are only **92 recognised events**, and the early-warning denominators are 92 and 308.
  - So 2 progressing lesions were apparently never recognised within follow-up, and they sit inside the 308 "benign" group.
  - This is not explained in the project. Confirm it with Aaditya before writing "308 stable lesions".

**Evaluation design.**
- 5-fold cross-validation, grouped by patient and stratified by outcome; all results are out-of-fold (W14 p.10).
- There is no held-out test split for this model. Held-out splits (400 / 240) belong to the Week 13 prototype only.
- 95% AUROC intervals come from a patient-level bootstrap (W14 p.10).
- The treatment cohort used 5-fold stratified CV repeated 5 times (W14 p.10).

**AUROC unit.**
- AUROC is computed **per visit**, "out-of-fold on 2,251 visits" (W14 p.1, p.11).
- It is not computed per lesion, so the question of which visit's score to use does not arise.
- The early-warning results (Section 7) are the per-lesion / per-patient analysis.

**Training label.**
- "A visit is positive if recognised progression follows within 6 months; benign visits whose 6-month window passes the end of follow-up are dropped" (W14 p.11). Target: "clinically recognised progression within 6 months" (W14 p.4).
- **Visits after recognition:** "the lesion is excised at that visit" (W14 p.11), so a progressing lesion has no visits after recognition, and none need dropping.
- **Not in project:**
  - whether the recognition visit itself is labelled positive or excluded;
  - the exact handling of a progressing lesion's visits more than 6 months before recognition. By the stated rule they would be y = 0.

**Clinical recognition in the generator.**
- A progressing lesion has a hidden change point. After it, the lesion "grows by up to 30%, becomes more asymmetric and irregular, darkens, develops red, black and blue-grey areas late, and gains up to 0.35 mm of elevation" (W14 p.11).
- "Progression counts as recognised once the change is overt, and the lesion is excised at that visit" (W14 p.11).
- **The numeric criterion for "overt" is not in project.**

---

## 2. Features

**Composition of the 84 features** (W14 p.4–5):
- the 13 M1 (2D) and 4 M2 (3D) measurements at the current visit;
- "three temporal versions of 16 of them";
- "six history summaries";
- the clinical data.

| Group | Count | Source |
|---|---|---|
| 2D appearance at the current visit (M1) | 13 | W14 p.4 |
| 3D morphology at the current visit (M2) | 4 | W14 p.4 |
| Change features: 16 measurements × 3 (change since baseline, rate per month since previous visit, least-squares slope) | 48 | W14 p.4–5; 16 × 3 **derived** |
| History / visit-timing summaries | 6 | W14 p.5 |
| Clinical / patient details (one-hot) | 13 | **derived**: 84 − 13 − 4 − 48 − 6 |
| **Total** | **84** | W14 p.4 |

**Feature names.** The exact names (column strings) are **not in project**. What the report gives:

- **M1, 13 features** (W14 p.4):
  - max Feret diameter;
  - area;
  - asymmetry (mask vs its reflection about both principal axes);
  - compactness P²/4πA;
  - border abruptness (edge gradient ÷ lesion contrast);
  - areas of the six dermoscopic colours (dark brown, black, blue-grey, white and red are named on p.3; the sixth, presumably light brown, is not named);
  - colour count (colours covering ≥ 3% of area);
  - lightness SD.

  Listed this way that makes 13, but the report does not itemise them, so the list is **derived**.
- **M2, 4 features** (W14 p.4): 98th-percentile elevation, volume, roughness (SD of high-pass residual), and the offset of the height-weighted centroid from the area centroid (height asymmetry).
- **Which 16 of the 17 measurements get temporal versions:** **not in project**.
- **History summaries.** Five are named: months in follow-up, visit count, new colour, % diameter growth, ever itch or bleeding (W14 p.4). **The sixth is not in project.**
- **Clinical variables** (W14 p.10): age, sex, skin type, family/personal history, nevus count, immunosuppression, site, itch/bleeding. Their one-hot encoding (13 columns) is **not in project**.
- **Feature names in the report's output** (W14 p.7, p.9) include:
  - "Red (vascular) area, change since baseline"
  - "Red area, trend per month"
  - "Border abruptness, change since baseline"
  - "Colour variation (lightness SD), change since baseline"
  - "Colour variation, change since last visit"
  - "Dark-brown area, change since baseline"
- **SHAP input groups and shares** (W14 p.9): 2D change over time 84.2%, 2D appearance at this visit 7.3%, 3D change over time 5.0%, clinical data 1.8%, 3D shape at this visit 1.7%. Change over time together is 89%.

**Trend.**
- "Least-squares slope over all visits so far" (W14 p.4).
- Its value when only one visit exists is **not in project**.

**Change per month.** The report uses two different definitions:
- **Model features (M3):** "rate per month since previous visit" (W14 p.4), i.e. (x(t) − x(t−1)) / (τ_t − τ_{t−1}).
- **Change detection (M5):** "change per month since baseline" (W14 p.4–5), i.e. (x(t) − x(0)) / (τ_t − τ_0).

**Missing visits.** No imputation; rates and slopes use whatever visits exist (W14 p.5).

**First visit.** Yes, it gets a risk score.
- "It is recomputed at every visit" (W14 p.5).
- Case A's first visit (month 0.0) has risk 0.0, Low (W14 p.13).
- The tier table counts 2,125 + 16 + 110 = 2,251 visits, i.e. all labelled visits (W14 p.6; sum **derived**).

---

## 3. Model

| Item | Value | Source |
|---|---|---|
| Method | Gradient-boosted trees; risk = 100·σ(Σ_{t=1}^{150} f_t(x)) | W14 p.4, p.5 |
| Library | scikit-learn 1.9 (stack); the estimator class is **not in project** | W14 p.3 |
| Number of trees | 150 | W14 p.4 |
| Max depth | 3 | W14 p.4 |
| Learning rate | 0.05 | W14 p.4 |
| Subsample | 0.8 | W14 p.4 |
| Min samples per leaf | 10 | W14 p.4 |
| Class weighting | **not in project** | — |
| Random seed | **not in project** | — |

- The `subsample` parameter suggests `GradientBoostingClassifier`, since `HistGradientBoostingClassifier` has no row-subsampling option in releases we know of. This is an inference; confirm it from the code.
- Calibration: expected calibration error 0.010 for the full model (W14 p.11).

---

## 4. Risk tiers

| Tier | Score | Recommendation | Visits | Followed by progression within 6 months | Source |
|---|---|---|---|---|---|
| Low | < 10 | Routine follow-up | 2,125 | 16 (0.8%) | W14 p.6 |
| Moderate | 10–30 | Short-term re-imaging at 3 months | 16 | 3 (19%) | W14 p.6 |
| High | ≥ 30 | Specialist review, consider excision biopsy | 110 | 93 (85%) | W14 p.6 |

- **Thresholds:** θ₁ = 10 and θ₂ = 30. "The cut-offs were fixed before evaluation" (W14 p.5). How they were chosen beyond that is **not in project**. They were not reported as tuned on training data.
- **Risk velocity:** "the change since the previous visit" (W14 p.5). It is **not per month**.
  - Case A's record shows `risk_velocity` 81.6 at month 11.3 (W14 p.7), against risk 0.1 at month 8.3 and 81.7 at 11.3 (W14 p.13).
  - 81.7 − 0.1 = 81.6, so velocity is the raw difference in risk points between consecutive visits (**derived**). Per month it would have been about 27.
- **Specialist-review flag** (conformal):
  - set when the conformal set holds both outcomes or neither (W14 p.5);
  - target coverage 90%, empirical 89.7%; 7.7% of visits routed to review (W14 p.9);
  - accuracy on visits decided automatically 97.2%; 7.1% of progression visits routed to review (W14 p.10).

---

## 5. Change detection and alerts

**Method.**
- Change per month since baseline, expressed as a **robust z-score** against non-progressing lesions: z_k = (Δx_k/Δt − median_k) / (1.4826·MAD_k) (W14 p.4–5).
- **Threshold:** flag at **z > 3.5** for **8 features**, plus new colour and itch/bleeding (W14 p.4).
- **Which 8 features: not in project.**
- Whether the median and MAD are computed within each training fold only: **not in project**.

**Named warnings.**
- Only "Symptomatic (itch/bleeding)" appears verbatim (W14 p.7).
- The full list of flag names is **not in project**.

**Alert condition for the early-warning results.**
- "An alert is the first High score (≥ 30) for the models, or the first visit meeting the rule" (W14 p.11).
- The M5 change flags are **not** part of the alert condition.

**Lead time.**
- Months from the first alert to clinical recognition. This is implied by case A: High at month 11.3, recognised at 16.3, reported as "5 months before recognition" (W14 p.6, p.12).
- A formal definition is **not in project**.

---

## 6. Baselines

| Baseline (as named in W14) | Inputs | Source |
|---|---|---|
| Single visit, 2D + 3D + clinical | Current-visit 2D, 3D and clinical features | W14 p.11 |
| Single visit, 2D + clinical | Current-visit 2D and clinical features | W14 p.11 |
| Longitudinal, no 3D | All except the 3D features | W14 p.11 |
| Change rule | "≥ 1 mm growth or new colour" | W14 p.12 |

- **Both single-visit baselines include clinical details.** There is no "2D only" model in the project.
- **Same hyperparameters as the full model:** **not in project**. "Five cross-validated models" are mentioned (W14 p.3), but their settings are not.
- **1 mm growth, first visit or previous visit:** the reference is **not stated** in the project.
  - Case A is consistent with growth measured from the first visit: 2.89 mm → 3.45 mm by month 11.3 is described as "only 0.6 mm growth … under the 1 mm rule" (W14 p.12–13, p.15). That is an inference, not a stated rule.
  - The definition of "new colour" (for example, a colour reaching ≥ 3% of area that was absent at baseline) is **not in project**.

---

## 7. Results

**Progression prediction** (out-of-fold, 2,251 visits; W14 p.11):

| Model | AUROC (95% CI) | AUPRC | Brier | Sensitivity at 90% specificity |
|---|---|---|---|---|
| Full: longitudinal + 2D + 3D + clinical | 0.983 (0.967–0.994) | 0.860 | 0.014 | 97.3% |
| Longitudinal, no 3D | 0.982 (0.965–0.993) | 0.853 | 0.015 | 97.3% |
| Single visit, 2D + 3D + clinical | 0.940 (0.922–0.962) | 0.685 | 0.027 | 83.0% |
| Single visit, 2D + clinical | 0.886 (0.859–0.918) | 0.589 | 0.032 | 69.6% |

- **AUROC to 4 decimals:** **not in project**. The report gives 3 decimals, and recomputing needs the code.
- **0.982 or 0.983?** The **full model is 0.983** (W14 p.1, p.11). 0.982 is the *longitudinal model without 3D* (W14 p.11), and that is the number in the sentence "raises AUROC from 0.886 to 0.982" (W14 p.11, p.15). The KSCST proposal that quotes 0.982 is not in this project.
- **95% CIs:** as in the table, from a patient-level bootstrap with **150 resamples** (W14 p.14, defects table: "500-sample bootstraps" reduced to "150 bootstrap samples").
  - **A 2,000-resample CI is not in project** and cannot be computed without the code.
- **p-value**, full model vs single visit with 3D (DeLong or paired bootstrap): **not in project**.
- **Arithmetic from the reported numbers (derived):**
  - 3D adds 0.054 to a single visit (0.940 − 0.886; also stated on W14 p.11).
  - History adds 0.043 on top of 3D (0.983 − 0.940).

**Early warning, patient level** (W14 p.11–12):

| Approach | Progressions flagged before recognition | Median lead time (IQR) | Benign lesions falsely flagged |
|---|---|---|---|
| Full longitudinal model | 80 / 92 (87.0%) | 3.4 months (3.0–5.5) | 5 / 308 (1.6%) |
| Single-visit model | 58 / 92 (63.0%) | 3.1 months (2.8–3.9) | 18 / 308 (5.8%) |
| Change rule (≥ 1 mm growth or new colour) | 71 / 92 (77.2%) | 4.9 months (3.1–6.5) | 112 / 308 (36.4%) |

- Percentages to one decimal are **derived**: 80/92 = 86.96%, 71/92 = 77.17%, 58/92 = 63.04%, 5/308 = 1.62%, 18/308 = 5.84%, 112/308 = 36.36%.
- Which single-visit model (with or without 3D) the early-warning row uses is **not in project**.
- **Flagged late vs never:** 92 − 80 = **12** progressions were not flagged before recognition by the model (**derived**). How many of those were flagged late and how many never is **not in project**. The same split for the rule (21) is also not in project.
- **False alerts:** model 5 / 308 (1.6%) against rule 112 / 308 (36.4%), i.e. 22.4 times fewer (**derived**).
- **Case studies** (W14 p.12–13):
  - **A (patient 187):** High at 11.3 months, 5.0 months before recognition and 2.7 months before the rule; the single-visit model never alerted.
  - **B (351):** a benign lesion growing 55% stays Low (maximum 0.9); the rule flags it from month 3.4.
  - **C (45):** one bad segmentation gives a confident false High of 88 at month 11.7.

---

## Corrections needed in the Person 2 draft (Claude Doc "MelanoTrack IEEE Paper: Modelling Sections")

These sentences in the draft contradict the W14 report:

1. **III.F training label.** "y = 1 if its lesion progresses" is wrong. Visits are labelled: y = 1 if recognised progression follows **within 6 months** (W14 p.11).
2. **III.E rate.** r_k(t) is written as change since the *first* visit divided by elapsed time. The model's feature is the rate **since the previous visit**; the since-baseline rate is the one M5 uses (W14 p.4).
3. **III.E first score.** "a lesion receives its first risk score [at the second visit]" is wrong. Every visit is scored, including the first (W14 p.5, p.13).
4. **III.F tiers.** "fixed on training data before testing" should be "fixed before evaluation" (W14 p.5). θ₁ = 10 and θ₂ = 30.
5. **III.F risk velocity.** It is the change since the previous visit, **not divided by months** (W14 p.5, p.7, p.13).
6. **III.F baselines.** There is no "2D only" model: the single-visit baselines are "2D + clinical" and "2D + 3D + clinical" (W14 p.11).
7. **III.G change detector.**
   - It uses a **robust** z (median and 1.4826·MAD), not the mean and SD.
   - The threshold is z > 3.5, on 8 features, against non-progressing lesions (W14 p.4).
   - The rate it uses is change per month **since baseline**.
8. **III.G alert condition.** The alert is the **first High score (≥ 30)**; change flags do not trigger it (W14 p.11).
9. **TABLE [W].**
   - Add the size rule's lead time: 4.9 months (IQR 3.1–6.5).
   - Add the model's IQR: 3.0–5.5.
   - Consider adding the single-visit row (58/92, 3.1 months, 18/308).
10. **TABLE [F] counts.** 13 / 4 / 48 / 6 / 13; the last value is derived (W14 p.4–5).

---

## Could not be found in the project

- The pipeline source code and any saved result files (predictions, metrics JSON or CSV).
- The exact names of the 84 features.
- The sixth history summary, and which 16 measurements get temporal versions.
- The estimator class, class weighting and random seed.
- How the tier thresholds 10 and 30 were chosen (beyond "fixed before evaluation").
- Which 8 features M5 flags, the full list of named warnings, and whether M5 reference statistics are computed inside each fold.
- The numeric definition of "overt" clinical recognition, and how the recognition visit itself is labelled.
- Whether the single-visit baselines use the same hyperparameters, and which single-visit model the early-warning row uses.
- The reference visit for the 1 mm rule and the definition of "new colour".
- AUROC to 4 decimals; 2,000-resample bootstrap CIs; a DeLong or paired-bootstrap p-value.
- The flagged-late / never-flagged split.
- Why 94 progressing lesions give 92 recognised events.

**To fill these:** get the Phase-I pipeline from Aaditya (the driver script, the generator and its fixed seeds) and add it to the repository. Then the missing numbers can be recomputed with the same seeds, without touching the reported results.
