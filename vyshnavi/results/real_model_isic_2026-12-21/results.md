# A risk model trained and tested on REAL follow-up (2026-12-21)

Research only. Same 634 held-out test lesions as the first real run (`../real_followup_isic_2026-12-20/`). None of
their images was seen by any model, and none of their patients is in the training set. Code: `vyshnavi/real_followup/`.

## What changed

1. **Alignment that works on real visits** (`align.py`). The production aligner matches skin texture, which fails on
   real visits months apart: about 9 % aligned in the first run. The new aligner works on the lesion itself:
   - it crops around the lesion, so zoom and device no longer matter
   - it tries both orientations of the lesion's main axis, as taken and mirrored
   - it refines the fit with ECC on the lesion's internal pattern

   **89 % of real test lesions now align** (88 % of all 1,668 test visit pairs).
2. **Scale-free change features.** Real visits have no common physical scale, so the features don't depend on size
   in pixels:
   - pattern change inside the aligned lesion
   - outline overlap, and new and lost area
   - changes in asymmetry, border, colour count, dark and blue-grey share, colour spread and texture
   - embedding distance, and the change in melanoma probability per year
3. **Trained on real serial lesions.** The training set is 1,543 lesions (48 melanomas) from 533 ISIC patients,
   none of whom is in the test set. The model is gradient boosting, chosen by 5-fold cross-validation by patient on
   the training set. The test set was scored once.

## Results on the 633 scored test lesions (34 melanomas; 95 % patient bootstrap)

| Model | AUROC | AUPRC | Lesions given a category |
|---|---|---|---|
| Production v2 (first real run, 625 lesions with a risk) | 0.836 (0.747-0.895) | 0.225 | 8 % |
| Single image: melanoma probability at the last visit | 0.893 (0.799-0.954) | 0.447 | - |
| Change only (no single-image score) | 0.887 (0.802-0.944) | 0.494 | - |
| **New: image + change** | **0.915 (0.832-0.971)** | **0.676** | **100 %** |

- On the same 625 lesions as production v2, the new model scores 0.918 against 0.836.
- Against the single image, the gain is +0.023 AUROC (-0.006 to +0.057). That is suggestive but not significant
  with 34 melanomas. AUPRC rises from 0.45 to 0.68, so the melanomas sit higher in the ranking.
- The change features alone, without the single-image classifier, reach 0.887. So real change over time carries
  real signal.

**Categories.** The cut-offs were set on training cross-validation to catch 90 % and 98 % of melanomas:

| | Specialist | Shortened | Routine |
|---|---|---|---|
| Melanoma (34) | 28 | 4 | 2 |
| Benign (599) | 101 | 94 | 404 |

- 32 of 34 melanomas were flagged.
- The 2 marked routine are a melanoma in situ (IL_3872027), and a lesion whose earlier images were labelled benign
  (IL_9330370). Both had low single-image scores (0.10 and 0.18).
- 33 % of benign lesions were flagged (17 % referred). For comparison, and chosen on the test set so only
  descriptive: at the same 32 of 34 melanomas caught, the single image flags 42 % of benign lesions and the new model
  flags 31 %.

## Caveats

- **34 test melanomas.** The intervals are wide. These results are evidence, not proof.
- **The training images are not clean for the image classifier.** It was trained on some of these images, which is
  why its cross-validated AUROC on the training set (0.98) is higher than on test (0.89). The model may lean on it
  more than it should. The test set is clean, so the test numbers stand.
- **Cut-offs are low** (specialist referral at score 0.0106), because the classifier is overconfident on training
  images. Recalibrate them on clean real data before any use.
- **Every scored lesion gets a category.** The quality and unfamiliar-image checks of production are not applied
  here. A lesion whose visits did not align is still scored, and its alignment quality is one of the
  model's inputs. A clinical
  version must keep the production safety checks.
- **One archive.** The data is mostly UQ, from 2 to 11 visits. It has not been checked on another clinic, on darker
  skin types, or by body site.
- **Not wired into the website.** Nothing outside `vyshnavi/` changed.

## Reproduce

```bash
python vyshnavi/training/temporal/isic_serial.py --benign 600         # test set (once)
python vyshnavi/real_followup/extract.py --set test --procs 4         # about 15 min on 4 CPUs
python vyshnavi/real_followup/extract.py --set train --benign 1500 --procs 4   # about 40 min
python vyshnavi/real_followup/train.py
```
