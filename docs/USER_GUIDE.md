# MelanoTrack user guide

MelanoTrack compares dermoscopic photos of one skin lesion over several visits and suggests a follow-up category. A doctor
reviews every result. **The AI is a research model and is not for clinical use.**

## 1. Start

Open three PowerShell windows in the project folder. The first-time setup is in the [README](../README.md).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\dev\start_ml_service.ps1 -Model trained -Version v2
powershell -ExecutionPolicy Bypass -File scripts\dev\start_backend.ps1 -Model trained -Version v2
cd frontend; npm run dev
```

Open http://localhost:5173. The banner at the top must say **RESEARCH MODEL — NOT FOR CLINICAL USE**. If it says
"trained weights not found", run `scripts\dev\download_models.ps1` and restart the first two windows.

## 2. Sign in

These demo accounts exist when `SEED_DEMO=true`. Their password is `SEED_DEMO_PASSWORD` in `.env`, or the default in
`backend/app/core/config.py`.

| Role | Page | Sign in with | Can do |
|---|---|---|---|
| Technician | Hospital sign in | `DEMO01`, `tech@demo.example` | Register patients, add visits, upload photos, run analyses |
| Doctor | Hospital sign in | `DEMO01`, `doctor@demo.example` | All of that, plus see results, review them and write reports |
| Hospital admin | Hospital sign in | `DEMO01`, `admin@demo.example` | Manage staff, see results, release reports |
| Patient | Patient sign in | `patient@demo.example` | See own photos, shared documents and released reports |
| Platform admin | Platform admin (bottom of the start page) | the address and password in `.env` | Manage hospitals, read the audit log |

## 3. Add visits and photos

1. Open **Patients** and choose a patient, or click **Register patient**. Consent must be recorded before an analysis.
2. Open a lesion, or click **Add lesion**.
3. Click **Record visit**, enter the date and click **Add visit**.
4. On the new visit, choose the photos and click **Upload**. Use dermoscopic photos: the model refers all others.

## 4. Run an analysis

On the lesion page click **Run analysis**. It takes a few seconds and the page updates by itself. The model needs photos from
at least two visits; with one visit it only records a baseline. Technicians see the progress but not the result.

## 5. Read the result

- **Category:** Routine monitoring, Shortened follow-up interval, or Specialist referral recommended.
- **Risk score:** from 0 to 1. **Risk = simulated progression, not a diagnosis.** The marks at 0.17 and 0.39 separate the
  three categories.
- **What changed, Trend and Measurements per visit:** the measured size, colour, shape and border.
- **Difference map:** the first and the latest photo side by side, the latest one turned and scaled to match, with yellow
  lines around the areas whose colour clearly differs. **It shows image change, not proof of cancer.** Hair, glare, pressure
  or lighting can also be marked. Scaling can hide growth, so read the size from the measurements. If the two photos could not be aligned there is no map, and the page says why.
- **Highlight map:** the parts of one photo that most affected the image classifier. It does not explain the risk score and
  can fall outside the lesion. Do not rely on it alone, and not at all if the page says it failed its check.

Then choose **Your category**. Give a reason if you disagree with the AI or if it gave no category. After that, click
**Create report**, **Sign report** and **Release to patient**. The patient sees nothing before the release.

### What "No category" means

The card says **Needs dermatologist review** and lists the reason. The model was not sure enough, so a clinician must decide.
It does **not** mean that the lesion is harmless. Common reasons:

| Reason shown | What you can do |
|---|---|
| Visits could not be aligned reliably | Compare the photos yourself with **Compare visits** |
| Image quality too low | Retake the photo |
| Lesion outline is uncertain | Check the outline under the photo, and confirm or redraw it |
| Images unlike the model's training data | Judge the photo without the AI |
| Model uncertainty is high, or result on a category boundary | Judge the case without the AI |
| Trained model files not found | Install the files and run the analysis again |

In our test, 160 of 415 simulated cases got no category.

## 6. What is simulated

- The model was trained and tested on **simulated** follow-up. It has never been tested on real repeat visits.
- `DEMO-SIM-1` and `DEMO-SIM-2`: all visits are generated from one public photo each. Their visit notes say so.
- The other demo patients use computer-drawn pictures.
- All demo names are invented.

## 7. Known limits

- Melanomas that do not change visibly can be missed: 4 of 17 were marked routine in our test.
- Skin tone, age and body site were not evaluated for the sequence model.
- The model does not assess treatment response from skin photos. The separate page **Treatment response** (doctor and hospital admin menu)
  measures how radiologists' tumour outlines changed between two CT scans. It does not predict response and it is not skin imaging. Upload all files of one
  patient: the BL and FU outlines and the CSV table. Rules: [CT_RESPONSE_RULES.md](CT_RESPONSE_RULES.md).

**Why the model gave this score** lists the visit and the measured changes that moved the score most. Each line is the model run again with one thing
changed. It explains the model, not the lesion.

More detail: [MODEL_CARD_v2.md](MODEL_CARD_v2.md).
