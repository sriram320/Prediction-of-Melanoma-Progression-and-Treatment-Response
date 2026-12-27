# MelanoTrack: project plan for the full system (v3)

Status as of 22 Dec 2026, on branch `v3-full-system` (from `main` at `a0af531`). This file says what exists today
for each project objective, what is missing, and the order of the work. Everything ends in one system (the website
and its ml-service) and one paper.

## The five objectives

| # | Objective |
|---|---|
| 1 | Develop and validate a longitudinal multimodal AI framework for predicting melanoma progression |
| 2 | Three-dimensional lesion characteristics |
| 3 | Explainable AI |
| 4 | Identify high-risk temporal changes |
| 5 | Estimate treatment response using serial clinical and dermoscopic imaging |

## Where each objective stands today

### 1. Longitudinal multimodal framework: partly done

Done:
- **Model v2 in the website.** Five GRU sequence networks over EfficientNet-B3 image embeddings, U-Net outlines,
  class-conditional conformal gate and every safety check (`ml_service/app/adapters/longitudinal.py`,
  `ml_service/app/longitudinal/`, `docs/MODEL_CARD_v2.md`).
- **v2 results on simulated follow-up:** AUROC 0.960 on 415 ISIC 2017 test lesions
  (`results/paper_v2_2026-12-13/results.md`).
- **v2 on real follow-up** (`vyshnavi/results/real_followup_isic_2026-12-20/`):
  - 634 ISIC serial lesions, 34 melanomas.
  - AUROC 0.836, below the single-image score's 0.899.
  - 92 % of lesions get no category, because the website's aligner fails on 91 % of real visit pairs.
- **A real-data model** (`vyshnavi/real_followup/`, results in `vyshnavi/results/real_model_isic_2026-12-21/`):
  - A lesion-centred aligner works for 89 % of real test lesions.
  - Gradient boosting on scale-free change features plus the single-image probability.
  - Test AUROC 0.915 (0.832-0.971) on 633 lesions.

Missing:
- **The real-data model is research only.**
  - Its training lesions were not checked against the image classifier's training images.
  - Its cut-offs came from training cross-validation and are very low (0.0106 for specialist referral).
  - It applies none of the production safety checks.
  - It is not in the ml-service or the website.
- **"Multimodal" is not met.** The model uses only dermoscopic images. Age, sex and body site reach the ml-service
  (`ml_service/app/contract.py`), but no model uses them. `training/sequence/train_sequence.py` leaves them out on
  purpose, because the follow-up was simulated.
- **Validation on a second, independent serial dataset** has not been done.

### 2. Three-dimensional lesion characteristics: missing

- **Only a placeholder exists.** The database and the ml-service contract accept a `3d_tbp` image modality
  (`.agents/skills/melanotrack-platform/references/database_schema.md`, `model_integration.md`). The model refers
  any image that is not dermoscopic, and no 3D measurement is computed or shown.
- **No 3D data is on this laptop.**
- **Candidate data:**
  - ISIC 2024 SLICE-3D: 401,059 lesion crops from 3D total-body photography, with per-lesion 3D measurements. One
    time point per lesion, so it is not serial.
  - The University of Queensland longitudinal dataset: 3D total-body photography tiles, which need a data reuse
    agreement that a person must accept.

### 3. Explainable AI: partly done

Done (`ml_service/app/longitudinal/explain.py`):
- **Highlight map:** Grad-CAM-style saliency on the image classifier (`saliency_map`).
- **Difference map:** colour change, first against latest visit, as an unsigned CIEDE2000 map (`difference_map`).
- **Plain-language change sentences** (`change_summary`).
- **The sequence model's attention weight per visit**, shown in the website's visit timeline
  (`frontend/src/pages/clinical/VisitScrubber.jsx`).

Missing:
- **SHAP or other feature attributions** for any model.
- **Signed difference maps** (darker or lighter, larger or smaller).
- **Difference maps between consecutive visits**, not only first against latest.
- **A fix for the highlight map**, which on DEMO-SIM-1 is strongest in a photo corner (`docs/DEMO_SCRIPT.md`).

### 4. High-risk temporal changes: partly done

Done:
- **v2 measures change** in area, border, colour and asymmetry between visits, and the website reports it in
  plain sentences.
- **Six named change flags** (`vyshnavi/melanotrack_addons/change_flags.py`): enlargement, asymmetric growth,
  border, new colour, blue-grey area and darkening.
  - They were fitted on real benign follow-ups.
  - They fired for 17 % of benign lesions but only 1 of 13 melanomas, because real visits were not aligned
    (`vyshnavi/results/real_followup_isic_2026-12-20/change_flags_check.json`).
  - They are not installed.

Missing:
- **Flags refitted on visits aligned with the lesion-centred aligner**, and validated on held-out patients.

### 5. Treatment response: partly done (synthetic only)

Done:
- **The website records treatments.** Treatment events are in the backend (`backend/app/models/clinical.py`).
  The lesion page says that the AI model does not assess treatment response from skin photos
  (`frontend/src/pages/clinical/LesionTimeline.jsx`).
- **Response assessment on CT** (page "Treatment response", `docs/CT_RESPONSE_RULES.md`): measures the change in tumour volume between two real CT scans
  from radiologists' outlines. A calculation: it does not predict response and it is not skin imaging.
- **A treatment-response model** (`vyshnavi/melanotrack_addons/treatment.py`, `vyshnavi/training/treatment/`):
  - L2 logistic and ridge regression, refitted at each visit, with a guard for pseudo-progression.
  - Results on a **synthetic** cohort of 160 patients: week-6 AUROC 0.928 against 0.836 for size alone
    (`vyshnavi/results/treatment_synthetic_2026-12-20/`). These numbers check the code only.

Missing:
- **Real treated lesions with serial images.** None is available.
- **Predicting treatment response in the website.** The attempt on real CT outlines was no better than chance (branch `wp8-ctresponse`).

## Work packages

| WP | Objectives | Goal | Depends on |
|---|---|---|---|
| WP1 | 1, 4 | Model v3 trained and validated on real follow-up, beside v2 (`MODEL_VERSION=v3`), every v2 safety check kept, test set scored once under a committed protocol | none |
| WP2 | 1 | Clinical metadata (age, sex, body site) as model input, compared with and without it on the same test lesions | WP1 |
| WP3 | 2 | 3D lesion characteristics from 3D total-body imaging data (dataset, licence, measurements, model input or display) | data access |
| WP4 | 3 | Explainability: SHAP for v3, signed difference maps, consecutive-visit difference maps | WP1 |
| WP5 | 4 | Change flags refitted on aligned real visits and checked on held-out patients | WP1 |
| WP6 | 5 | Treatment response in the website, clearly labelled with what it was validated on | WP1, data |
| WP7 | all | Robustness on non-lesion images and a "not a lesion" output | WP1 |
| WP8 | all | The paper | WP1-WP7 |

Rules for every work package:
- Test lesions are scored once, after the choices are frozen in a committed protocol file, with 95 % patient
  bootstrap intervals.
- Datasets, images and weights stay out of git, in `training/data/`, which git ignores. Each dataset's licence and
  attribution are recorded.
- `vyshnavi/`, `results/paper_v2_2026-12-13/`, the v2 model files and the `models-v2` release are not changed.

## WP1 starting point (Phase 0 audit, 22 Dec 2026)

**Data on this laptop.** None of Vyshnavi's working files is here:
- No ISIC serial manifest and no metadata snapshot (`training/data/isic_serial/`).
- No extracted features (`training/data/real_followup/`).
- Her runs were on another machine, so the data has to be downloaded again.

**Data to fetch** (public ISIC bucket, sizes checked 22 Dec 2026):

| File | Size |
|---|---|
| Metadata snapshot `snapshots/ISIC_metadata.parquet` (dated 10 Dec 2026) | 8.1 MB |
| ISIC 2019 training ground truth, used by the leakage guard | 1.3 MB |
| ISIC 2020 training ground truth, used by the leakage guard | 2.4 MB |
| Serial images | about 0.9 MB each (12 sampled: 0.15-2.0 MB) |
| Test set: 2,470 images | about 2.2 GB |
| Training set (1,543 lesions in her run) | about 5-6 GB, estimated |

Free disk space on D: is 174 GB.

**Speed on this laptop** (one CPU process, measured with her `extract.py` on the v2 image models):

| Step | Time |
|---|---|
| Loading the image models | 0.6 s |
| One visit (outline, classifier, measurements), 300 px or a 3000 x 2000 JPEG | 0.53-0.65 s |
| One lesion-centred alignment with change measures | 0.41 s |

At about 3.9 visits per lesion this is about 4.7 s per lesion on one process:

| Run | Lesions | Estimated time on 4 processes |
|---|---|---|
| Test set extraction | 634 | about 15 min |
| Training set extraction | 1,543 | about 35-40 min |
| Training | — | minutes |

The image download time depends on the connection and is not included.

**Python on this laptop:**
- `backend/.venv` has numpy, scipy, OpenCV and onnxruntime. It does not have pandas or scikit-learn.
- `D:\ml-venv` has those plus pandas 2.2.3, scikit-learn 1.5.2 and onnx 1.17.
- **No Python here can read Parquet.** That needs pyarrow or fastparquet, so reading the metadata snapshot needs a
  new training-time dependency.
- **Her `train.py` needs a different scikit-learn.** It calls `LogisticRegression(alpha=10.0)`, which scikit-learn
  1.5.2 rejects (`TypeError: unexpected keyword argument 'alpha'`). The version she used is not recorded.

**Her tests:** 14 passed in `D:\ml-venv`. In `backend/.venv`, 13 passed and 1 was skipped, because it has no
pandas.

## Shipping a gradient-boosting model in the ml-service

The ml-service runs numpy, scipy, OpenCV and onnxruntime (`ml_service/requirements.txt`), with no scikit-learn.
Her aligner (`vyshnavi/real_followup/align.py`) needs only numpy and OpenCV, and her measurements come from
`ml_service/app/longitudinal/features.py`. So the only part that needs a decision is the model itself.

| Option | For | Against |
|---|---|---|
| **A. JSON tree dump + numpy evaluator** (recommended) | No new runtime dependency, no pickle, a small readable file. Each tree is threshold, feature, left, right, leaf value and which way a missing value goes. The score is the sum of leaf values plus the baseline, through a sigmoid; about 50 lines of numpy. A logistic model is a scaler plus coefficients in the same file. | The export reads scikit-learn's internal tree arrays, so the training version must be pinned. Missing values (NaN) must follow the same branch as in scikit-learn. A parity test against scikit-learn on every training and test row guards both. |
| B. ONNX via skl2onnx, run by onnxruntime | onnxruntime is already in the ml-service; a standard format. | skl2onnx is a new training-time dependency, and its onnx version must match onnxruntime 1.20. Float32 thresholds can send a value just at a split down the other branch, so scores can differ slightly. Missing-value handling in tree ensembles depends on the ONNX opset. Needs the same parity test. |
| C. Add scikit-learn to the ml-service and load a pickle | Exactly the training code path. | About 40 MB more in the ml-service and the Docker image. A pickle runs code when loaded and breaks across scikit-learn versions. A new compiled package on this laptop, where Windows Smart App Control has blocked new native DLLs before. |

Recommendation: **A**, with the parity test at training time and a stored checksum, as for the v2 files.
