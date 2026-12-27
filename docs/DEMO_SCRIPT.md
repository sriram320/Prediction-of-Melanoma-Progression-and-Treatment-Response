# Demo script: two simulated patients in 5 minutes

Uses model v2 and the patients `DEMO-SIM-1` and `DEMO-SIM-2`. Text in quotes is what to say.

## Before the demo

1. Create the two patients once. The commands are in the [README](../README.md), under "Two patients with simulated
   follow-up".
2. Start the three windows as in the [user guide](USER_GUIDE.md), section 1, with `-Model trained -Version v2`.
3. Open http://localhost:5173 and check that the top banner says **RESEARCH MODEL — NOT FOR CLINICAL USE**. Do not give the
   demo with the mock model: its results mean nothing.
4. Run both analyses once, so that a slow first start does not cost time.
5. Keep the browser tab visible. While it is hidden or minimised, the page does not update after **Run analysis again**.

## 0:00 Sign in

| Click | Say |
|---|---|
| **Hospital sign in**. Enter `DEMO01`, `doctor@demo.example` and the demo password. Click **Sign in**. | "MelanoTrack follows one skin lesion over several visits. I am signed in as a doctor." |
| Point to the banner. | "This is a research model. It is not for clinical use, and the page always says so." |

## 0:30 Patient 1: a lesion that changes

| Click | Say |
|---|---|
| **Patients**. Type `DEMO-SIM` in the search box. Click **Simulated Demo One**, then the lesion card. | "This patient is not real. The four visits are generated from one public photo of a melanoma." |
| Scroll to **Visit 1** and point to the note. Scroll back up. | "Every visit is marked as simulated follow-up." |
| **Compare visits**. Close the window. | "Here are the first and the latest visit side by side." |
| **Run analysis again**. Wait a few seconds. | "The model outlines the lesion, aligns the photos and reads all visits together." |
| Point to the result: **Specialist referral recommended**, risk score 0.94. | "It suggests a specialist. The line below says what the score means: simulated progression, not a diagnosis." |
| Point to **What changed**, then **Area vs first visit**. | "The measured area grew by 63 percent. The doctor can check these numbers." |

## 2:15 Say openly what the highlight map shows

| Click | Say |
|---|---|
| Under **Explanation maps**, click the **Highlight map**. Both maps open side by side; point to the right one. Close the window. | "This map shows what the image classifier looked at. Some of it is on the lesion, but the strongest spot is in the corner of the photo. So we do not use this map as evidence. It is a known weakness." |

## 2:45 The doctor decides

| Click | Say |
|---|---|
| Under **Doctor review**, keep **Specialist referral recommended** and click **Confirm AI result**. If it was reviewed before, point to the saved review. | "The AI only suggests. A doctor confirms or overrides it, and a change needs a reason." |

## 3:15 Patient 2: a stable lesion

| Click | Say |
|---|---|
| **Patients**, search `DEMO-SIM`, **Simulated Demo Two**, then the lesion card. | "This is a benign lesion, also simulated, with three visits." |
| **Run analysis again**. Point to **Routine monitoring**, risk score 0.01. | "The area is stable, and the model suggests routine monitoring." |
| Point to the line under the maps. | "Here the highlight map failed its own check, and the page tells the doctor not to rely on it." |

## 4:15 Limits

| Click | Say |
|---|---|
| Stay on the page. | "We tested on 415 lesions with simulated follow-up. 160 of them got no category, because the model was not sure. Those cases go to a clinician." |
| | "Its weak point is a melanoma that does not change visibly: 4 of 17 were marked routine." |
| Open **Treatment response** and upload the three files of `training/data/wp8/examples/example_1`. | "This compares tumour outlines drawn by radiologists on two CT scans. The total grew by 52% and there is one new lesion. It measures change. It does not predict response, and it is not skin imaging." |
| Stay on the page. | "We also tried to predict shrinking from the first CT alone. It was no better than chance, so the website does not do it." |

## If something goes wrong

| What you see | What to do |
|---|---|
| "trained weights not found" in the banner | Run `scripts\dev\download_models.ps1`, then restart the ml-service and the backend |
| "The model could not produce a result" | The ml-service is not running, or runs another model. Restart both with the same arguments. |
| No `DEMO-SIM` patients | Run the two commands from the README |
