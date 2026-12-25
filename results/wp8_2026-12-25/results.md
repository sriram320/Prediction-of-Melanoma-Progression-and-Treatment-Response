# WP8 results: can the baseline CT predict whether tumour volume shrinks?

**No. The model is not better than chance, and not better than total tumour volume alone.** By the protocol there is no second attempt.
Protocol: `training/wp8/PROTOCOL.md`, committed before training (`4889a9d`). Model frozen in `0b2d41e`, held-out patients scored once. Research only.

| Held-out patients: 88, of whom 51 shrink | AUROC (95% interval) | AUPRC | Brier score |
|---|---|---|---|
| Model (logistic regression, nine baseline inputs) | **0.566** (0.442 to 0.688) | 0.682 | 0.253 |
| One input: total baseline volume | 0.570 (0.453 to 0.689) | 0.660 | 0.242 |
| Difference | -0.004 (-0.164 to 0.157) | | |

- **Chance** is an AUROC of 0.50 and an AUPRC of 0.58 (the share that shrinks). Always giving the training share would have a Brier score of 0.244, better than the model.
- **Cross-validation** on the 205 training patients: model 0.561, one input 0.461. All boosting models were below 0.50.
- "Shrinks" means that the total tumour volume, new lesions included, falls by at least 30%.

## The same frozen scores with other definitions (described only)
| Outcome | Patients | Shrink | Model | One input |
|---|---|---|---|---|
| At least 65.7% smaller | 88 | 43 | 0.544 (0.425 to 0.665) | 0.570 (0.447 to 0.691) |
| Lesions outside the scanned area also counted | 88 | 51 | 0.566 (0.442 to 0.688) | 0.570 (0.453 to 0.689) |
| Without lesions whose follow-up volume is blank | 86 | 49 | 0.552 (0.432 to 0.673) | 0.581 (0.453 to 0.696) |

## Data
- 300 patients in the source, 7 excluded as corrupted (autoPET IV list), **293 used**: 205 training, 88 held out. 3,993 baseline and 3,058 follow-up lesions, measured from the masks.
- Several images per visit are added up; no lesion appears in two of them. Merged lesions count once. 29 lesions (21 gone, 8 new) lie outside the other scan and are left out.
- **Missing:** age, sex, treatment type and scan dates are not in the data. The site is "unclear" for 80 baseline lesions. 356 follow-up volumes are blank and count as 0.
- **Unofficial mirror** (huggingface.co/datasets/linghs007/Longitudinal-CT, revision `42d48bb2`), because the university's server was down. **Still to do:** compare it with the
  official files when the server is back. Licence CC BY-NC 4.0; citation in the protocol.

## Limits
- **Treatment type is unknown.** Response depends on the treatment, so this alone may explain the result.
- **One hospital**, and time between the scans is unknown.
- Only outlines and volumes were used, not the scan images. The result says nothing about models that read the images.
- 88 held-out patients give wide intervals: a small real effect cannot be ruled out.
- The baseline outlines were matched side by side with the follow-up scan, so they may not have been blind to it.
