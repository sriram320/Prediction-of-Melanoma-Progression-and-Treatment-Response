# vyshnavi/: temporal risk on real follow-up, and treatment response (research)

Everything for this work is in this folder. **Nothing outside it changes.** The ml-service, backend and website
behave exactly as before.

| Path | What it is |
|---|---|
| `melanotrack_addons/change_flags.py` | Six named change flags between visits: enlargement, asymmetric growth, border, new colour, blue-grey area and darkening. Each threshold is a quantile of the same change in benign follow-ups. |
| `melanotrack_addons/treatment.py` | Treatment response, rebuilt from the Week 14 M7 design: L2 logistic regression and ridge regression, re-estimated at every visit, with a guard for pseudo-progression. Returns `favourable` / `persistent` / `progression` / `pending`. |
| `training/temporal/` | Real serial images. `isic_serial.py` builds a set from the public ISIC archive, `real_sequences.py` takes the UQ dataset or any other manifest, `evaluate_real.py` runs the installed model on real follow-up, and `fit_change_flags.py` fits the flag thresholds. |
| `training/treatment/` | A synthetic treatment cohort, plus training and evaluation with repeated cross-validation. |
| `results/real_followup_isic_2026-12-20/` | **First run of model v2 on real follow-up**: 634 ISIC lesions with 34 melanomas, none seen in training. |
| `results/treatment_synthetic_2026-12-20/` | Treatment response on the synthetic cohort. These numbers check the code only. |
| `real_followup/` | **A risk model for real follow-up.** `align.py` aligns visits on the lesion itself. `extract.py` measures every visit, and `train.py` trains on real ISIC serial lesions and tests once on the held-out 634. |
| `results/real_model_isic_2026-12-21/` | **That model's results: AUROC 0.915 on real follow-up**, against 0.836 for production v2. |
| `tests/` | 14 tests: `python -m pytest vyshnavi/tests` from the repository root. |

## Main results

- **Real-data model (2026-12-21):** visits now align for 89 % of real lesions, against about 9 % before. Trained on
  1,543 real serial lesions and tested once on 633 held-out ones (34 melanomas), it scores AUROC 0.915
  (0.832-0.971), against 0.836 for production v2 and 0.893 for one image. Every lesion gets a category. 32 of 34
  melanomas are flagged, along with 33 % of benign lesions. Details: `results/real_model_isic_2026-12-21/results.md`.

- **Real follow-up:** the sequence model's AUROC is 0.836 (0.747-0.895), against 0.899 for the single-image score.
  92 % of lesions get no category, because the visits cannot be aligned for 91 % of them. No melanoma was marked
  routine. The change flags do not separate melanomas from benign lesions on real data. Details:
  `results/real_followup_isic_2026-12-20/results.md`.
- **Treatment response (synthetic only):** week-6 AUROC 0.928, against 0.836 for size change alone.

## Running

Run from the repository root. The scripts add `ml_service/` and `vyshnavi/` to the import path. Working files go
to `training/data/`, which git ignores.

```bash
python vyshnavi/training/temporal/isic_serial.py --benign 600
python vyshnavi/training/temporal/evaluate_real.py --manifest training/data/isic_serial/manifest.csv \
    --model ml_service/models/melanotrack-longitudinal/v2 --prefixes --procs 4 --draft 1500   # about 1.5 h on 4 CPUs
python vyshnavi/training/temporal/fit_change_flags.py --real training/data/real_eval/visits.csv
python vyshnavi/training/treatment/train_treatment.py
```

The model weights come from the `models-v2` GitHub release (`scripts/dev/download_models.ps1`).

## Next steps

- Test on a second, independent set of real serial images (another clinic), and by skin type and body site.
- Recalibrate the cut-offs on data the image classifier never saw, and add back the production quality checks.
- If the team agrees, wire the real-data model into the ml-service as a new model version, behind the research banner.
