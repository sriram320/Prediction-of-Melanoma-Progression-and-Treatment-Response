# Quick check protocol: one photo, one careful answer

Written 25 Dec 2026 on branch `demo-quickcheck`, **before any quick-check model was fitted and before any image was scored
for it**. The existing models, their cut-offs and the website's other pages stay unchanged.

## Answers the page may give
"See a dermatologist soon", "Looks like another skin problem - not assessed for cancer", "Cannot tell - please see a doctor",
"Not a skin photo". It never says safe, normal, benign or no cancer. A low cancer score is "Cannot tell".
No score is shown. The page is a research prototype for signed-in doctors and hospital admins; patients cannot open it.

## Input
The existing image classifier (v2, unchanged): mean of 8 views, on the picture as the website cleans it. Phone photos use its
256-number embedding, dermoscopy its nine diagnosis probabilities (saved temperature). The user says which kind of photo it is.

## Phone photos
| Class | PAD-UFES-20 | MILK10k close-ups | SCIN |
|---|---|---|---|
| Needs a doctor | melanoma, BCC, SCC | MEL, BCC, SCC/keratoacanthoma, Bowen's disease, other malignant | none |
| Benign lesion | nevus, seborrheic keratosis | NV, BKL, DF, VASC, other benign | none |
| Other skin problem | none | inflammatory or infectious | up to 2,000 cases, one image each (seed 0) |

- **Actinic keratosis is left out of training.** It is not one of the cancers, but it needs a doctor, so teaching the model that it
  is "benign" would be wrong. The share answered "See a dermatologist soon" is reported.
- SCIN labels are dermatologists' opinions from photos, not tissue tests. Only cases with no cancer, pre-cancer or lesion anywhere in
  their list of possible diagnoses are used as "other". **The cases with a cancer or pre-cancer in the list stay out of training**
  and serve as the source check below.
- **Sources confound classes.** Nearly all "other" photos come from SCIN and all lesions from the two other sets, so the model may
  learn the camera or the source instead of the disease. Accuracy across the pooled sets is therefore not reported as evidence.

**Model:** multinomial logistic regression on standardised embeddings. Weights: each class counts the same in total, and within
"needs a doctor" and "benign" PAD and MILK10k count the same. C from {0.001, 0.01, 0.1, 1}: the best mean of the two *within-source*
AUROCs (needs a doctor against benign, PAD and MILK10k separately); within 0.001 the smaller C wins. 5 folds grouped by patient
(PAD), lesion (MILK10k, no patient ID) or case (SCIN), stratified, seed 0, scaling inside each fold.

**Cut-offs, from out-of-fold training scores only:**
- *See a dermatologist soon:* P(needs a doctor) at or above the cut-off that catches 90 % of the cancers in PAD **and** in MILK10k
  (the lower of the two cut-offs).
- *Another skin problem:* below that cut-off, and P(other) at or above the lowest value that gives this answer to at most 1 % of the
  cancers of each source. A photo with a quality warning never gets it.
- **Source check, before DDI:** if more than 10 % of the held-out SCIN cases with a possible cancer or pre-cancer get "another skin
  problem", that answer is switched off and becomes "Cannot tell".

Reported before DDI, as a hint only: AUROC when trained without one lesion source and tested on it.

**Test: DDI, scored once, never trained on.** 656 photos. DDI was used once before, to test the "not a dermoscopy image" rejector; no
model or cut-off here was chosen with it. Reported with 95 % intervals (2,000 image resamples, seed 0): AUROC malignant against
benign; share of cancers and of melanomas caught ("See a dermatologist soon"); false alarms among benign photos; and every answer,
all by skin tone (Fitzpatrick I-II, III-IV, V-VI). DDI "malignant" includes cancers the model was not trained on (mycosis fungoides,
Kaposi sarcoma, metastases). DDI has no patient ID, so the intervals are probably too narrow.

**What the page shows for phone photos:**
- Only if the lower 95 % limit of the DDI AUROC is above 0.70 do phone photos get "See a dermatologist soon" or "another skin problem".
  Otherwise every phone photo of skin gets "Cannot tell - please see a doctor", and the page says why.
- "Another skin problem" is also switched off if more than 5 % of the DDI cancers get it.

## Dermoscopy photos
Score: P(melanoma) + P(BCC) + P(SCC) of the unchanged classifier. **Data it never saw:** MILK10k dermoscopy (no image in its training
sets), using the existing split by lesion.
- *Cut-off:* development half, the value that catches 90 % of the cancers (classes as in the table above).
- *Report, once:* test half: AUROC cancers against benign lesions, share caught for each cancer type, false alarms, actinic keratosis
  apart. 95 % intervals by lesion. (500 of these test images were used to test the rejector, never for this score.)
- *Ordinary moles:* false alarms on the latest dermoscopy photo of 500 random non-melanoma lesions (seed 0) of v3's calibration patients,
  whose images the classifier never saw. Intervals by patient. v3's test lesions are not read.
- *Shown:* the same rule, lower 95 % limit of the test-half AUROC above 0.70. At or above the cut-off: "See a dermatologist soon"; below:
  "Cannot tell - please see a doctor". A picture the frozen rejector calls not dermoscopy: "Cannot tell", with a hint to choose "phone".

## "Not a skin photo"
Binary logistic regression on the same embedding, balanced classes, C as above by cross-validation AUROC.
- *Skin:* the PAD, MILK10k close-up and SCIN images above, and 1,000 dermoscopy images (500 MILK10k development half, 500 serial, from the
  rejector's training images).
- *Not skin:* 1,000 Caltech-101 pictures (CC BY 4.0), without its face and background categories; folds grouped by category.
- *Cut-off:* at most 1 % of each skin source wrongly refused, out of fold (the highest of the per-source 99th percentiles).
- *Test, once:* 500 random COCO val2017 pictures with no person marked in them, another source than training; wrong refusals on DDI, by
  skin tone. Limit: hands, faces and people are not in the test.

## Rules
- Order: protocol, embeddings, fit, commit of `frozen.json` (cut-offs and SHA-256 of the model), then one scoring of DDI, the MILK10k
  test half, the ordinary moles and COCO. The script refuses to score twice or with uncommitted changes. Nothing is changed afterwards
  except the show/hide switches fixed above.
- **DDI terms** (Stanford University School of Medicine Dataset Research Use Agreement, accepted 24 Dec 2026): personal, non-commercial
  research only; no distributing, publishing or reproducing any part; no sharing of the link; no derivative works; no
  re-identification; not for patient care. Files stay outside the repository, no image is viewed, and no file name, metadata row,
  embedding or per-image score is saved or logged. Only totals and groups are reported.
- No image, embedding or model file goes into git.
- The page does not store the uploaded photo or the answer: the photo is held in memory only, never written to disk or the database. An
  audit row records that a check was made and with which model, without the photo and without the answer.

## Data
PAD-UFES-20 (CC BY, Federal University of Espirito Santo); MILK10k (CC BY-NC, MILK study team); SCIN (SCIN Data Use License, Google Research);
ISIC serial dermoscopy (as in `training/v3/PROTOCOL.md`); DDI (above); Caltech-101 (Li, Andreeto, Ranzato, Perona 2022, doi 10.22002/D1.20086,
CC BY 4.0); COCO val2017 (Lin et al. 2014; annotations CC BY 4.0, pictures under their Flickr licences).
