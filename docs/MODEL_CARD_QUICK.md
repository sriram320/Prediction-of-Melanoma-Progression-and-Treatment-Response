# Model card: quick check of one photo (melanotrack-quickcheck v1)

**Research prototype. Not a diagnosis, not for clinical use.** One photo in, one of these answers out: "See a dermatologist soon", "Cannot tell - please see
a doctor", "Not a skin photo". A fourth, "Looks like another skin problem - not assessed for cancer", exists but is switched off. It never says safe or no cancer,
and it shows no score.

**What it is.** The unchanged image classifier of v2 (mean of 8 views), a small logistic regression on its embedding for phone photos, and one for "not a skin photo".
Trained on PAD-UFES-20, MILK10k close-ups and SCIN; pictures without skin from Caltech-101. Protocol: `training/quickcheck/PROTOCOL.md`. Everything was frozen
before one scoring: `results/quickcheck_2026-12-25/results.md`.

| Photo | Test, never seen in training | Result (95 % interval) | On the page |
|---|---|---|---|
| Phone | DDI, 656 photos | AUROC 0.595 (0.543-0.646); 36 % of cancers and 8 of 21 melanomas caught; 18 % false alarms | **No opinion**: always "Cannot tell". The rule asked for a lower limit above 0.70 |
| Dermoscopy | MILK10k test half, 2,621 lesions | AUROC 0.860 (0.843-0.875); 88.5 % of cancers, 81.5 % of melanomas caught; 37.2 % false alarms | Shown |
| Dermoscopy, ordinary followed-up lesions | 500 lesions | 4.2 % false alarms (2.4-6.4) | |

## Limits
- **Phone photos: it does not work well enough**, on any skin tone. It caught 43 % of cancers on light, 36 % on medium and 27 % on dark skin (wide, overlapping intervals).
- **"Not a skin photo" is often wrong**: 24 % of the real DDI skin photos, among them 28 of the 171 cancers. 13 % of 500 pictures without skin were not recognised.
- **Sources confound classes.** Nearly all "other skin problem" training photos came from SCIN. 73 % of held-out SCIN photos with a possible cancer were called "another skin
  problem", so that answer is off.
- MILK10k comes from specialist clinics and most lesions were biopsied; it has many more cancers than daily practice.
- DDI has no patient ID, so its intervals are probably too narrow. It had been used once before, to test another check. It must not be used to improve this model.

**Privacy.** The photo is held in memory and never written to disk or the database. The audit log records that a check was made, not the answer. Patients cannot open the page.

**Data.** PAD-UFES-20 (CC BY), MILK10k (CC BY-NC), SCIN (SCIN Data Use License), ISIC serial dermoscopy, Caltech-101 (CC BY 4.0), COCO val2017 (test only), DDI (Stanford
research use agreement; test only, totals only).
