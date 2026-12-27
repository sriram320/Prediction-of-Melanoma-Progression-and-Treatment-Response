# Quick check: test results, scored once

Protocol: `training/quickcheck/PROTOCOL.md`. Model and cut-offs were committed before scoring (`training/quickcheck/frozen.json`). Intervals: 95 %.

## What the page shows

- Phone photos, cancer answer: **NOT shown** (rule: lower limit of the DDI AUROC above 0.70; it is 0.543).
- "Looks like another skin problem": **NOT shown** (source check: 73.2% of the held-out SCIN cases with a possible cancer got it, limit 10 %; DDI cancers that got it: 0.0%, limit 5 %).
- Dermoscopy photos, cancer answer: **shown** (lower limit 0.843).

## Phone photos: DDI, never trained on

What the phone model answers, whether or not the page shows it.

| Group | AUROC, malignant against benign | Cancers caught | Melanomas caught | False alarms, benign | Wrongly "not a skin photo" |
|---|---|---|---|---|---|
| All | 0.595 (0.543 to 0.646) | 35.7% (61/171; 28.7% to 42.7%) | 38.1% (8/21; 19.0% to 57.1%) | 18.1% (88/485; 14.8% to 21.6%) | 24.1% (158/656; 20.9% to 27.4%) |
| Skin tone I-II | 0.573 (0.478 to 0.669) | 42.9% (21/49; 28.6% to 57.1%) | 42.9% (3/7; 0.0% to 85.7%) | 25.8% (41/159; 18.9% to 32.1%) | 17.3% (36/208; 12.0% to 22.1%) |
| Skin tone III-IV | 0.606 (0.526 to 0.686) | 36.5% (27/74; 25.7% to 47.3%) | 42.9% (3/7; 14.3% to 85.7%) | 15.6% (26/167; 10.2% to 21.6%) | 29.5% (71/241; 24.1% to 35.3%) |
| Skin tone V-VI | 0.597 (0.497 to 0.692) | 27.1% (13/48; 14.6% to 39.6%) | 28.6% (2/7; 0.0% to 71.4%) | 13.2% (21/159; 8.2% to 18.3%) | 24.6% (51/207; 18.4% to 30.9%) |

Melanoma against benign, all skin tones: AUROC 0.557 (0.443 to 0.669).

DDI has no patient ID, so these intervals are by image and probably too narrow. DDI was used once before, to test the dermoscopy rejector.

**Sources confound classes:** in training nearly all "other" photos came from SCIN and all lesions from PAD-UFES-20 and MILK10k.

| Trained without one source, tested on it | AUROC |
|---|---|
| trained without PAD-UFES-20, tested on it | 0.879 |
| trained without MILK10k, tested on it | 0.794 |

## Dermoscopy photos: MILK10k test half, never seen by the classifier

- AUROC, cancer against benign lesion: 0.860 (0.843 to 0.875)
- Cancers caught: 88.5% (1599/1806; 87.0% to 90.0%)
- False alarms, benign lesions: 37.2% (270/725; 33.8% to 40.8%)
- False alarms, latest photo of 500 ordinary followed-up lesions: 4.2% (21/500; 2.4% to 6.4%)

| Diagnosis | "See a dermatologist soon" |
|---|---|
| melanoma | 81.5% (181/222; 76.6% to 86.5%) |
| basal cell carcinoma | 91.8% (1150/1253; 90.3% to 93.3%) |
| squamous cell carcinoma, keratoacanthoma, Bowen's disease | 81.5% (264/324; 77.2% to 85.8%) |
| other malignant | 57.1% (4/7; 14.3% to 85.7%) |
| nevus | 27.8% (106/381; 23.4% to 32.5%) |
| benign keratosis | 49.0% (129/263; 43.0% to 55.1%) |
| dermatofibroma | 48.4% (15/31; 32.3% to 64.5%) |
| vascular | 26.9% (7/26; 11.5% to 42.3%) |
| other benign | 54.2% (13/24; 33.3% to 75.0%) |
| actinic keratosis | 78.7% (48/61; 67.2% to 88.5%) |
| inflammatory or infectious | 58.6% (17/29; 41.4% to 75.9%) |

## Pictures that are not skin: 500 COCO photos without people

| Sent as | "Not a skin photo" | All answers |
|---|---|---|
| chosen as phone photo | 87.2% (436/500; 84.4% to 90.0%) | {"see_dermatologist": 10, "other_skin_problem": 2, "cannot_tell": 52, "not_skin": 436} |
| chosen as dermoscopy | 87.2% (436/500; 84.4% to 90.0%) | {"see_dermatologist": 1, "other_skin_problem": 0, "cannot_tell": 63, "not_skin": 436} |

DDI: Stanford University School of Medicine Dataset Research Use Agreement (accepted 24 Dec 2026). Totals and groups only; nothing per image is stored.
