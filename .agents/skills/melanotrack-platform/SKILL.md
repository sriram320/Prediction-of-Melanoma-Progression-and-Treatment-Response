---
name: melanotrack-platform
description: >-
  Project memory for the MelanoTrack web platform (Longitudinal Multimodal AI for
  Early Melanoma Progression Prediction - Aaditya Rajvinod & Sriram, mentor Dr. Satheesha T.Y.).
  Use this skill for ANY work in d:\MAJOR__PROJECT_WEB_DEV: building or modifying the
  FastAPI backend, React+Vite frontend, PostgreSQL schema, encrypted file storage,
  patient/hospital logins and RBAC, AI-model integration (ModelAdapter / ml-service),
  PDF report generation, Docker Compose deployment, or answering questions about the
  project's Week 1/2/4 design documents (modules M1-M11, S1-S3, FR-xx, NFR-xx).
---

# MelanoTrack Platform Skill

A secure, multi-hospital web platform where hospital staff upload a patient's serial
lesion scans and documents, an AI model predicts melanoma progression risk, a doctor
reviews the result and signs a report, and the patient logs in to view it.

## 1. Read first (progressive disclosure)
| Need | File |
|---|---|
| What the research project is and what the design docs require (M1-M11, FR/NFR) | [references/project_context.md](references/project_context.md) |
| PostgreSQL DDL, enums, constraints, indexes | [references/database_schema.md](references/database_schema.md) |
| REST endpoints, auth flow, request/response shapes, permissions | [references/api_contract.md](references/api_contract.md) |
| Plugging in the teammates' trained model, mock adapter, safety wrapper | [references/model_integration.md](references/model_integration.md) |
| Original weekly documents (plain text + figures) | [references/source_docs/](references/source_docs/) |
| Full human-facing implementation document | [docs/Implementation_Document.md](../../../docs/Implementation_Document.md) |

## 2. Locked decisions (do not change without asking the user)
- **Backend:** Python 3.11, FastAPI, SQLAlchemy 2.0 async (asyncpg), Alembic, Pydantic v2.
- **Frontend:** React 18 + Vite, React Router, TanStack Query, Recharts, **vanilla CSS** (no Tailwind).
  Dark clinical theme: navy `hsl(222 47% 8%)`, teal accent `hsl(186 80% 48%)`, fonts Inter/Outfit.
- **DB:** PostgreSQL 16. The DB also serves as the job queue (`inference_jobs`, `FOR UPDATE SKIP LOCKED`), so there is no Redis.
- **Files:** encrypted **local disk** volume `/data/storage` (NOT MinIO, NOT DB blobs).
  AES-256-GCM per-file DEK, wrapped by `STORAGE_MASTER_KEY`. Files are never served statically.
- **Runtime:** Docker Compose services: `db`, `backend`, `worker`, `ml-service`, `frontend`, `caddy`.
  (docker-compose.yml implements `frontend` + `caddy` as one `web` container: `deploy/web.Dockerfile` builds the
  SPA and Caddy serves it and proxies `/api`.)
- **Local development (user's laptop):** native **PostgreSQL 18** on `localhost:5432` (+ pgAdmin), backend and
  ml-service in `backend/.venv` (Python 3.11), frontend via `npm run dev`. Docker is for deployment.
- **Roles (5):** `super_admin`, `hospital_admin`, `doctor`, `technician`, `patient`.
- **Two logins:** `/hospital/login` (hospital code + email + password) and `/patient/login`
  (email/phone + password). Patients are onboarded only through an invite code.

## 3. Non-negotiable invariants (from design docs; enforce in backend, never only in UI)
1. `referral_flag = true` ⇒ `risk_category IS NULL` (DB CHECK + service layer). NFR-03 / FR-11.
2. Any model error, timeout (>60 s) or invalid output ⇒ store a prediction with `referral_flag=true`,
   reason `model_error`. Never return a silent or default-benign result.
3. A lesion with a single visit ⇒ baseline only, no risk score.
4. Patients see **only** `reports.status = 'released'` and documents with `visible_to_patient = true`.
   Patients never see raw predictions.
5. Every clinical query is scoped by `hospital_id` (via the `get_scope` dependency). Patients are scoped to their own `patient_id`.
6. `audit_log` is append-only (trigger blocks UPDATE/DELETE; hash chain). Log every file access,
   prediction, review, sign, release and login.
7. The ml-service receives **de-identified** data only (pseudonym_id, age_band, sex, site, Fitzpatrick type).
8. While `MODEL_ADAPTER=mock`, the UI and PDFs show the watermark "MOCK MODEL — NOT FOR CLINICAL USE".
   When the trained weights are missing every analysis is a referral (`model_files_missing`) and nothing of the mock's answer
   is kept (user decision, 2026-12-14); banner, result card and clinician PDF say "MOCK MODEL — trained weights not found".
   Only a mock chosen on purpose (`MODEL_ADAPTER=mock`) gives a category.
   With a trained model, the result card and clinician PDF show its name and version, "RESEARCH MODEL — NOT FOR CLINICAL USE"
   and "Risk = simulated progression, not a diagnosis". Treatment response is shown only as "Future work", never as a number.

## 4. Repository layout
```text
backend/app/{core,models,schemas,api/v1,services,workers,templates}  backend/alembic  backend/tests
ml_service/app/{main.py,contract.py,adapters/}   ml_service/models/<name>/<version>/  (gitignored)
training/{melanotrack_ml/ (team's Week 5-9 code + results + splits), notebooks/ (Colab), tools/}
frontend/src/{styles,api,auth,components,layouts,pages/<portal>}
deploy/Caddyfile   docker-compose.yml   .env.example   storage/ (gitignored)
docs/Implementation_Document.md      Week1/2/4 *.docx (repo root, original design docs)
```

## 5. Common procedures
- **Local dev (native, Windows):** once: `scripts\dev\setup_local_db.ps1` (creates role/db from `.env`; asks for
  the `postgres` password). Then `scripts\dev\start_backend.ps1` (migrate + seed + uvicorn :8000),
  `scripts\dev\start_ml_service.ps1` (:8100), and `cd frontend && npm run dev` (:5173, proxies `/api`).
- **Local tests:** `cd backend && .venv\Scripts\python -m pytest -q` (creates/drops `melanotrack_test` on the server
  from `DATABASE_URL`/`.env`; role needs CREATEDB; files go to a temp folder, never to `storage/`).
- **Synthetic scans** (no real patient data): the demo seed adds a 3-visit lesion for `patient@demo.example`;
  `python -m app.scripts.synthetic <dir>` writes 3 JPEGs for trying uploads.
- **Simulated demo patients** (`DEMO-SIM-1` specialist, `DEMO-SIM-2` routine with v2): run
  `training/sequence/paper_v2/demo/make_demo_visits.py` (ML venv), then `python -m app.scripts.seed_simulated_demo`. Never
  commit the photos. The strongest spot of the v2 highlight map on `DEMO-SIM-1` is in a photo corner, not on the lesion.
- **Protected files in the SPA:** never put `/api/v1/files/...` in an `<img src>` (no token is sent). Use
  `SecureImage` / `utils/files.js` (fetch with the token → blob: URL).
- **Windows Smart App Control** on the dev laptop blocks low-reputation native DLLs (greenlet 3.5.x was blocked).
  Pin known-good versions (`greenlet==3.1.1`) instead of upgrading native wheels blindly.
- **Demo accounts** (SEED_DEMO=true) use the reserved `.example` domain (`.local` fails email validation):
  super admin `admin@melanotrack.example`; DEMO01 staff `admin@ / doctor@ / tech@demo.example`; patient
  `patient@demo.example`; all with `SEED_DEMO_PASSWORD`. Invite code `DEMO-INVITE-2026` + DOB 1988-11-02.
- **Start the stack (Docker):** `docker compose up -d --build`, then check `curl http://localhost:8080/api/v1/health`.
- **New migration:** `docker compose exec backend alembic revision --autogenerate -m "<msg>"` then
  `docker compose exec backend alembic upgrade head`. Review autogenerated SQL for enums and triggers
  (Alembic does not autogenerate the triggers; write them with `op.execute`).
- **Seed super admin:** `docker compose exec backend python -m app.scripts.seed`.
- **Backend tests:** `docker compose exec backend pytest -q`.
- **Frontend dev (hot reload):** `cd frontend && npm run dev` (proxy `/api` → `http://localhost:8000`).
- **Integrate the real model:** follow [model_integration.md §5](references/model_integration.md).
- **Train the model:** see `training/README.md`. Google Colab (T4) notebooks write to Google Drive
  (`MyDrive/melanotrack/`); edit `training/notebooks/NN_*.py` and rebuild the `.ipynb` with
  `python training/tools/build_notebooks.py`. Test a notebook on CPU with fake data before handing it over. Keep the
  430-image ISIC 2017 test set (`training/melanotrack_ml/splits/isic2017_splits.csv`) for final scores only.
  Models are exported to ONNX and run on CPU with ONNX Runtime in the ml-service.
- **PDF reports** use fpdf2 (pure Python). Font: `REPORT_FONT_PATH`, else DejaVu (Docker) or Arial (Windows), else core
  Helvetica (Latin-1 only). Indic-script names need a font with those glyphs (e.g. Noto Sans Kannada) via `REPORT_FONT_PATH`.
- **Charts** use Recharts via `frontend/src/components/charts.jsx` (colours read from the CSS tokens; 2px lines, r=4
  markers with a surface ring, columns <= 24px with 4px rounded ends, one axis per chart, table view or text alongside).
  Risk colours always come with an icon and a label.
- **Fairness ground truth:** doctors record histopathology on excision/biopsy treatments (Treatments card on the lesion
  page). Without it the fairness report shows rates only (no sensitivity/specificity/calibration).
- **Audit chain check:** `POST /audit/verify` (super admin, Audit log page). Tests tamper with a row by switching off
  `trg_audit_no_update` as the table owner and expect a mismatch.
- **Verify the safety wrapper:** set `MOCK_FORCE_ERROR=1` on ml-service, run analyze, and expect `referral_flag=true`.
  (Automated in `backend/tests/test_analysis.py`, which mounts the real ml-service in-process.)
- **Analysis jobs locally:** the API runs the worker itself (`EMBEDDED_WORKER=true`); start the ml-service too or every
  analysis becomes a `model_error` referral. `GET /api/v1/health` shows `model_match` (registry vs ml-service).

## 6. Coding conventions
- API prefix `/api/v1`; routers in `app/api/v1/<group>.py`; business logic lives in `app/services/`, not in routers.
- Every route declares `Depends(require_roles(...))`. Clinical routes also use `Depends(get_scope)`.
- IDs are UUIDv4 (`gen_random_uuid()`); timestamps are `timestamptz` in UTC; dates are `date` (visit_date).
- Pydantic schemas: `XCreate`, `XUpdate`, `XOut`. Never return `password_hash`, `wrapped_dek` or `storage_path`.
- Frontend: one CSS token file `src/styles/index.css`; component CSS modules or BEM classes;
  every interactive element has a unique `id`; one `<h1>` per page.
- Avoid technical ML jargon in patient-facing text (NFR-08).

## 7. Implementation status (UPDATE THIS as phases complete)
| Phase | Status |
|---|---|
| P0 Foundations (compose, skeletons, design system) | ✅ Done 2026-10-23 (native local run verified; `docker compose up` not yet run) |
| P1 Auth & tenancy | ✅ Done 2026-10-23 (20 backend tests pass; super-admin + hospital-admin consoles; other portals are shells) |
| P2 Records & encrypted files | ✅ Done 2026-10-24 (36 backend tests pass; staff patient register/record/lesion timeline/uploads/documents; patient My scans + Documents) |
| P3 Inference pipeline (mock) | ✅ Done 2026-10-31 (50 backend + 10 ml-service tests; analysis runs in ~2.6 s on the demo lesion; doctor/admin analysis panel, technician jobs page) |
| P4 Doctor review & PDF reports | ✅ Done 2026-10-31 (58 backend tests; worklist, review/override, outline editor, treatments, report editor, sign/release/amend, patient Reports page) |
| P5 Dashboards, fairness, audit viewer | ✅ Done 2026-10-31 (64 backend tests; risk trend + measurement charts, hospital activity dashboard, fairness report for SA/HA/DR with CSV export, audit viewer for SA/HA with hash-chain verification, histopathology results on biopsies/excisions; migration 0004) |
| P6 Real model integration | ✅ Built 2026-12-13 (research model on simulated follow-up; real serial data still needed): Sriram trains the model on Google Colab with the team's Week 5-9 code (`training/`). Step 1 (U-Net segmentation, notebook 01) trained 2026-11-01 as 0.1.0 (1,946 train images = ISIC 2017 + new ISIC 2018; test Dice 0.907 TTA vs 0.900 Week 5, confidence AUROC 0.875; ONNX in `ml_service/models/melanotrack-longitudinal/0.1.0/`, 0.8 s/image 8-view on CPU). Step 2 (EfficientNet-B3 classifier + 256-d embedding + OOD stats + numpy Grad-CAM, notebook 02) trained 2026-11-01 as 0.1.0 on 49,972 images (ISIC 2017 train + ISIC 2019/2020, deduplicated, split by lesion/patient; best epoch 4 of 15): ISIC 2017 test melanoma AUROC 0.870 [0.824-0.910] vs 0.802 best in Week 9; internal ISIC 2019/2020 test AUROC 0.934, ECE 0.010 after temperature 1.19; installed next to the segmentation files and re-checked on the laptop CPU. Known gaps: ISIC 2020 melanoma sensitivity 0.37 at the pooled Youden threshold (AUROC 0.875), and the embedding OOD score flags 0/39 synthetic non-dermoscopy images, so step 4 adds image-level gates. Step 3 (sequence model, trained 2026-12-13 on the laptop CPU, `training/sequence/`): five GRU-128 + attention networks on 2,215 ISIC lesions with SIMULATED follow-up (1,967 kept); on 415 ISIC 2017 test lesions AUROC 0.961 [0.942-0.977] for melanoma-or-suspicious-change vs 0.905 change features, 0.743 area growth, 0.684 single image; ECE 0.050, conformal coverage 0.848 (target 0.90). With all referral checks: 0/61 changing melanomas but 6/17 melanomas WITHOUT visible change end in routine monitoring; 26% of lesions are withheld (referral). Step 4: `LongitudinalAdapter` (`ml_service/app/adapters/longitudinal.py`, code in `app/longitudinal/`), `register_model.py`, research banner/watermark, per-model thresholds in the UI; verified live end to end on a scratch database (about 8 s for 5 visits on CPU), 24 ml-service + 64 backend tests, all 39 non-dermoscopy pictures refer. Default is still the mock; switch with `start_ml_service.ps1 -Model trained` + `register_model activate`. Open: real serial data, the questions below |
| Model v2 in the website (branch `p7-v2-default`) | ✅ Built 2026-12-14. v2 = sequence model retrained on the grouped split, image models unchanged from 0.1.0, class-conditional conformal gate (stable 0.2978, progressed 0.8088), t1 0.1742, t2 0.3928. Default in `.env.example`, Compose and the start scripts; `MODEL_VERSION=v0.1.0` and `MODEL_ADAPTER=mock` still work. Weights: `scripts/dev/download_models.ps1`. Parity on the 415 test lesions: the website gives the same category as the paper evaluation for 394 (94.9%), NOT an exact match, because the website outlines with 8 views (paper 1), aligns to the first visit it has, uses 8 views for the OOD check (paper 2), stores whole days and rounds the risk. 21 categories differ; 7 of them get a category the paper withheld. The user accepted this and keeps the 8-view outline (2026-12-14): do not change the pipeline or thresholds to force a match |
| P6b Real follow-up + treatment response (research) | 🟡 Code built 2026-12-20, no real data yet: `training/temporal/` (UQ manifest, evaluation of the installed model on real serial images, change-flag thresholds from benign follow-ups) and `training/treatment/` (Week 14 M7 rebuilt: L2 logistic + ridge, re-estimated at every visit, trained on a SYNTHETIC cohort, week-6 AUROC 0.928 synthetic). ml-service: `app/longitudinal/change_flags.py` and `treatment.py`, loaded only if `change_flags.json` / `treatment.json` sit in the model folder; without them output is unchanged (no flags, response `pending`). UI note "Future work" unchanged. First REAL follow-up run (ISIC archive serial dermoscopy, 634 lesions / 34 melanomas, no training overlap; `results/real_followup_isic_2026-12-20/`): sequence AUROC 0.836 vs 0.899 single image, 92 % referred because cross-visit registration fails on 91 %; no melanoma marked routine; change flags do not separate on real data (not installed). |
| P7 Hardening (RLS, backups, tests, FHIR) | ⏳ Not started |

## 8. Open questions for the user (remove when answered)
- Patient login: implemented as email **or** phone + password (per api_contract). Is SMS OTP needed?
- P3 added `ambiguous_prediction` to the reason codes and optional per-visit outputs (`visits[].features`,
  `melanoma_probability`) to the contract. Per-visit Grad-CAM images are not in the contract yet: needed?
- P3 requires recorded consent before an analysis can be queued. Confirm this is the hospital policy.
- Release currently has no patient notification (no SMS/email provider). Needed? (MSG91 / Twilio / SMTP.)
- Patient names in Kannada/Devanagari script need an Indic font for PDFs. Should we ship Noto fonts?
- P5 fairness report: "flagged" = anything other than routine monitoring (shortened interval counts as flagged) and
  groups under 10 lesions are marked too small. Confirm both with the team/mentor. Should histopathology also record
  melanoma in situ / dysplastic naevus as separate classes?
- Super admin audit view hides free-text reasons and patient names. Is that the right line for the platform owner?
- Should the audit head hash be exported somewhere automatically (e.g. nightly with the backups, P7)?
- Can patients see raw scan images before a report is released? (Implemented as yes, images only, excluded
  visits hidden; never quality scores, notes or AI output. Confirm.)
- Should technicians be able to remove a wrongly uploaded image? (P2 has no delete; a doctor can exclude the visit.)
- Does the server have an NVIDIA GPU? (Less critical now: trained models run on CPU with ONNX Runtime.)
- Implemented as the cautious default, please confirm the wording: while the trained model is active the UI and PDFs
  show "RESEARCH MODEL — NOT FOR CLINICAL USE" instead of the mock watermark.
- Segmentation τ_seg: 0.85 (Week 5) is used for trained models (`trained_model_min_mask_confidence`); it flags 5% of
  test images. The value tuned on validation (0.94) flags 22% but misses fewer bad masks. Confirm 0.85?
- Melanomas without visible change are the model's weak spot (6 of 17 test cases end in routine monitoring, because
  the single-image classifier scores them low too). Should a high single-image melanoma probability alone force a
  referral? At a threshold with 5% false alarms on the calibration split (0.19) it would catch some, not all.
- Doctor-corrected outlines are not sent to the ml-service (contract gap): a re-run measures with the U-Net outline
  again. Add the confirmed mask to `ImageInput`?
- Real serial dermoscopy: access to the UQ longitudinal dataset (Sci Data 2025) to be requested by the user/mentor.
  Once downloaded, correct `UQ_COLUMNS` in `training/temporal/real_sequences.py` (guessed names).
- Real follow-up: registration fails for 91 % of real lesion pairs (skin SIFT built for simulated visits). Next
  step is an aligner for real visits (lesion-interior or learned matching), then fine-tuning on the ISIC serial lesions.
- Treatment response: which setting (systemic therapy for cutaneous/in-transit metastases, topical therapy for
  lentigo maligna, other)? Real treated-lesion images need a clinical partner. May the UI ever show the category
  (today: "Future work" only)?
- Hosting target (lab machine / cloud VM / local demo) and domain for HTTPS.
- Keep the name "MelanoTrack"?
