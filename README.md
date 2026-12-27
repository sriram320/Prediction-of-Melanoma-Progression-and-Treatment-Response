# MelanoTrack

Web platform for the project *Longitudinal Multimodal AI for Early Prediction of Melanoma Progression and
Treatment Response* (team: Aaditya Rajvinod, Trinakhi, Vyshnavi Reddy, Ayman, Sriram Kundapur · mentor Dr. Satheesha T.Y.).

Hospital staff upload a patient's serial lesion scans, an AI model estimates progression risk, a doctor reviews and
signs a report, and the patient sees the released report. **AI decision support only, not a diagnosis.**
The design is in [docs/Implementation_Document.md](docs/Implementation_Document.md).

## Team and status

| Member | Contribution in this repository |
|---|---|
| Aaditya Rajvinod Gowda | Temporal change flags, a real-follow-up evaluation and a treatment-response experiment, on a branch that was not merged (pull request 1, closed, "off by default") |
| Trinakhi | Not recorded in this repository. To be added by the member |
| Vyshnavi Reddy (`vyshnavireddy12`) | `vyshnavi/`: real follow-up evaluation, a real-data risk model and a treatment-response model (research, not wired into the website). Merged on 21 Dec 2026 (pull requests 2 and 3) |
| Ayman Khan | Explainable AI: Grad-CAM visual explanations, temporal lesion change analysis, uncertainty estimation, confidence assessment and identification of low-confidence predictions (standalone demonstration). |
| Sriram Kundapur | The website, the v2 and v3 model integration, the paper evaluation (`results/paper_v2_2026-12-13`), the 3D body scan, quick check, difference map and CT treatment-response pages, and the experiments below |

**Tag `phase1-v2`** marks the state of `main` before the demo merge (`0b4b372`).

**Done and in `main`:** the web platform (patients, visits, analysis, doctor review, reports, patient portal, audit log, fairness
report), model v2 (the grouped-split sequence model, with its paper evaluation), model v3 (beside v2, set with `MODEL_VERSION=v3`),
the 3D body scan page, the quick check of one photo, the difference map between two visits, and the CT treatment-response page.

**Did not work, has clear limits, or is not shown on the website:**

| Experiment | Branch | Result |
|---|---|---|
| Model v3: does follow-up add anything over the latest photo? | `v3-full-system` | Not shown: AUROC 0.897, +0.025 over the latest photo alone (-0.011 to +0.066). 3 of 20 test melanomas were marked routine monitoring |
| Response to anti-PD-1 treatment, from tumour gene data taken before treatment (not photos) | `wp6-response` | Trained on Liu 2019 (at chance there, 0.49), tested once on Riaz and Hugo: AUROC 0.67 (0.53 to 0.80), not better than mutation burden alone (0.63). Not shown on the website |
| Treatment response from CT outlines (predicting shrinkage) | `wp8-ctresponse` | 0.566 (0.442 to 0.688) against 0.570 for total volume alone. Not better than chance. Only the measurement page (merged) is shown |
| Change warnings (wp4b) | `wp4b-flags` | Passed its rule on calibration, but on lesions already used. Among Memorial Sloan Kettering patients it also flagged 25% of benign lesions. Not shown on the website |
| Phone photos cancer check (quick check) | `demo-quickcheck` | Failed the 0.70 rule on DDI (AUROC 0.595). Phone photos of skin get "Cannot tell - please see a doctor" |
| Malignant or benign from 3D body scan measurements | `wp3-3dtbp` | Works as a scan score (AUROC 0.931), but flags 22% of benign lesions; shown on the 3D page with its limits |
| False alarms of v2, v3 and the change warning on new UQ patients | `wp7-uq` | v3 gives no answer for 45% of non-cancer lesions; the change warning fires for 10.8% |

Full details, numbers and intervals are in each branch's `results/` folder and its protocol under `training/`.

**Other branches:** `wp2-clinical` (clinical data and SHAP, with an overnight summary), `wp4-flags`, `wp5-reject` (rejector,
tested on PAD-UFES-20: 35.8% rejected, all should be rejected), `datasets-audit` (MILK10k, PAD-UFES-20 and SCIN overlap checks).
`frontend-redesign` and all `demo-*` branches are already in `main`.

**Not in git, on purpose:** patient images, datasets, model weights, `.env`, storage keys, generated reports and personal documents.

## Run locally (Windows, native PostgreSQL)

Prerequisites: PostgreSQL (tested with 18) running on `localhost:5432`, Python 3.11 (`py -3.11`), Node 20+, and an
internet connection for the first start.

1. **Environment.** `.env` holds local secrets and is never committed. To start fresh, copy `.env.example` to `.env` and
   fill in `POSTGRES_PASSWORD` (also inside `DATABASE_URL`), `JWT_SECRET` and `STORAGE_MASTER_KEY` (the comments explain how
   to generate each one).
2. **Database, once.** This creates the `melanotrack` role and database with the password from `.env`. It asks for
   your `postgres` superuser password and does not store it:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\dev\setup_local_db.ps1
   ```
   (Or in pgAdmin: create a login role `melanotrack` with *Can login* + *Create databases* and the
   `POSTGRES_PASSWORD` from `.env`, then a database `melanotrack` owned by it.)
3. **Model files** (about 139 MB, not in git). Without them every analysis is referred, marked "MOCK MODEL — trained
   weights not found".
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\dev\download_models.ps1
   ```
   The files come from the release named in `MODEL_RELEASE_URL` (see `.env.example`) and are checked by SHA-256.
   The small `rejector.json` ("not a dermoscopy image") comes from the release `rejector-v2` of the same repository, and
   the files of model v3 from the release `model-v3`. The 3D body scan model comes from the release `model-3d-tbp`
   and the quick check model from `model-quickcheck`.
4. **Backend** (migrates, seeds, serves on :8000). The first start creates `backend\.venv` and installs the packages of both
   services, which takes a few minutes; let it finish before step 5.
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\dev\start_backend.ps1
   ```
5. **ml-service** (:8100), in a second terminal:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1
   ```
6. **Frontend** (:5173), in a third terminal:
   ```powershell
   cd frontend; npm install; npm run dev
   ```
   Open http://localhost:5173. API docs: http://localhost:8000/api/docs.

### Demo accounts (created when `SEED_DEMO=true`)

| Portal | Login | Password |
|---|---|---|
| Platform admin (`/admin/login`) | `admin@melanotrack.example` | `SEED_SUPERADMIN_PASSWORD`, changed at first sign in |
| Hospital (`/hospital/login`), code `DEMO01` | `admin@demo.example`, `doctor@demo.example`, `tech@demo.example` | `SEED_DEMO_PASSWORD` |
| Patient (`/patient/login`) | `patient@demo.example` or `+919800000001` | `SEED_DEMO_PASSWORD` |
| Patient activation (`/patient/activate`) | invite `DEMO-INVITE-2026`, date of birth `1988-11-02` | you choose |

`SEED_DEMO_PASSWORD` is the line of that name in your `.env`. `.env.example` sets it to the default, which is the value of
`seed_demo_password` in `backend/app/core/config.py` and applies when the line is absent. It is for a local demo only;
change it for anything shared, and never leave it empty (an empty value means no password).

The demo seed also gives `patient@demo.example` a lesion with three visits of **synthetic** scans (no real patient
data) and two documents, one of them shared with the patient. To try uploading, generate sample scans with
`backend\.venv\Scripts\python -m app.scripts.synthetic sample_scans` (run from `backend`).

### What each demo needs

| Demo patients | What you need | What model v2 shows |
|---|---|---|
| Ordinary demo patients (created on the first start) | Only a fresh clone and the model files | Lakshmi Iyer (3 visits): **No category**, the visits could not be aligned. Arjun Shetty (1 visit): baseline only |
| Simulated demo patients `DEMO-SIM-1` and `DEMO-SIM-2` | The ISIC images and the output of `export_timelines.py` | `DEMO-SIM-1`: specialist referral. `DEMO-SIM-2`: routine monitoring |

**"No category" for Lakshmi Iyer is expected, not a fault.** The ordinary demo pictures are synthetic drawings, not photos,
and v2 cannot align them. Use them to try the website; use the simulated patients to see v2 give a result.

**The simulated patients cannot be recreated without the dataset.** Their visits are generated from two public ISIC images
and labelled "SIMULATED FOLLOW-UP" in the visit notes. No image is in git, and none must be committed. On a computer that
has the images, the training environment (here `D:\ml-venv`) and the training run's files in `training/data` (which
`export_timelines.py` reads), from the repository root:

```powershell
D:\ml-venv\Scripts\python training\sequence\paper_v2\parity\export_timelines.py
D:\ml-venv\Scripts\python training\sequence\paper_v2\demo\make_demo_visits.py
cd backend; .venv\Scripts\python -m app.scripts.seed_simulated_demo
```

### Running an AI analysis

Open a lesion that has scans (as a doctor or technician) and choose **Run analysis**. The API runs the job queue
itself, so the ml-service (step 5) must be running; if it is not, the result is a referral with "The model could not
produce a result", never a silent default. Doctors and hospital admins see the result and explanation maps; technicians
see progress only.

The model is chosen in `.env`: `MODEL_ADAPTER=trained` with `MODEL_VERSION=v2` (default), `v3` or `v0.1.0`, or `MODEL_ADAPTER=mock`.
The trained model is a **research model, not for clinical use**; v2 is trained on simulated follow-up visits. Its weights are not
in git: download them as in step 3 above, then restart the ml-service and the backend. Without the weights no result is given: every analysis is referred to a clinician and
marked "MOCK MODEL — trained weights not found".

The image classifier and outline model were trained on images from the ISIC archive. All model files are shared for research use only. They are not a medical device and must not be used for clinical decisions. Check the licence of each ISIC dataset before any other use.

**Model v3** is trained on real follow-up photos and runs beside v2. The download in step 3 installs both. To use v3, set `MODEL_VERSION=v3` and restart both services. Its risk means something else: see [docs/MODEL_CARD_v3.md](docs/MODEL_CARD_v3.md) and
the demo cases with both models in [docs/DEMO_V2_V3.md](docs/DEMO_V2_V3.md).

**3D body scan lesion** (doctor and hospital admin menu) is a separate model for the measurements of a 3D total-body scan: upload a CSV file, one row per lesion. See
[docs/MODEL_CARD_3D.md](docs/MODEL_CARD_3D.md). Example rows are not in git; with the SLICE-3D data, `training/wp3/export_website.py examples` makes them. The five benign example lesions score 3 not flagged and 2 flagged (both false alarms).

**Quick check** (doctor and hospital admin menu) takes one photo and gives one careful answer, for example "See a dermatologist soon" or "Cannot tell - please see a doctor". It never says that a spot is harmless, and
it gives no opinion on phone photos, because it failed its test on them. To open the site on a phone on your own hotspot, start the backend and the ml-service and then run
`powershell -ExecutionPolicy Bypass -File scripts\dev\phone_access.ps1`; closing that window switches it off. See [docs/MODEL_CARD_QUICK.md](docs/MODEL_CARD_QUICK.md).

**Treatment response** (doctor and hospital admin menu) compares radiologists' tumour outlines on two CT scans of one patient: total volume before and after, lesions gone or new, and shrinking, stable or growing.
It measures change, does not predict response and is not skin imaging. Rules, licence and citation: [docs/CT_RESPONSE_RULES.md](docs/CT_RESPONSE_RULES.md). Example files are not in git (CC BY-NC 4.0); with the
dataset, `python training/ctresponse/examples.py` makes them.

Results, safety checks and known limits: [docs/MODEL_CARD_v2.md](docs/MODEL_CARD_v2.md). How to use the website:
[docs/USER_GUIDE.md](docs/USER_GUIDE.md). A five-minute demonstration: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md). Details: `.agents/skills/melanotrack-platform/references/model_integration.md`.

### Reviewing a result and issuing a report

1. As the doctor, open **Worklist** and pick a result (referred cases come first).
2. On the lesion page, check the analysis panel and outlines, then **confirm or override** the AI category in
   *Doctor review* (a reason is required when you override, or when the model referred the case).
3. **Create report**, edit the plain-language summary and recommendation, then **Sign**. Signing creates the patient
   and clinician PDFs and locks the report.
4. **Release to patient** (doctor or hospital admin). Only now does the patient see it under **Reports**.
   Corrections are made with **Amend**, which creates a new version that replaces the old one once released.

### Dashboards, fairness report and audit log

- **Hospital admin → Dashboard**: current AI results, monthly activity and review turnaround.
- **Fairness report** (hospital admin, doctor, platform admin): rates by skin type, body site, device and lighting.
  Sensitivity, specificity and calibration appear once doctors record **histopathology results** on biopsies or
  excisions (lesion page → Treatments).
- **Audit log** (hospital admin for their hospital, platform admin for all): searchable; the platform admin can
  **Verify hash chain**.
- The lesion page shows the **risk trend** and each measurement over the visits (doctors and admins).

### Tests

```powershell
cd backend; .venv\Scripts\python -m pytest -q
cd ..\ml_service; ..\backend\.venv\Scripts\python -m pytest -q tests
```
The suite uses the database server from `.env`, but creates and drops its own `melanotrack_test` database and stores
files in a temporary folder, so your development data is never touched.

## Deploy with Docker

1. **Environment.** Copy `.env.example` to `.env` and fill in `POSTGRES_PASSWORD`, `JWT_SECRET` and `STORAGE_MASTER_KEY` (the
   comments explain how to generate each one). Compose does not start without a `.env`.
2. **Model files.** They are git-ignored and are mounted into the containers from `./ml_service/models`, so they must be on
   this computer before you start:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\dev\download_models.ps1
   ```
   Without them the stack still starts, but every analysis is referred and the banner shows "MOCK MODEL — trained weights
   not found". If you download them later, run `docker compose restart backend ml-service`.
3. **Start.**
   ```powershell
   docker compose up -d --build
   ```
   Then open http://localhost:8080. Compose runs its own PostgreSQL 16 container.

## Never commit

`.env`, `storage/`, or model weights in `ml_service/models/`.
