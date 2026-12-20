# Temporal risk on real serial images

Tools for moving the risk model from simulated to real follow-up. Nothing here changes the installed model.

| File | What it does |
|---|---|
| `real_sequences.py` | One manifest format for any serial dataset (columns in its docstring), plus `uq_to_manifest` for the University of Queensland longitudinal dataset. |
| `evaluate_real.py` | Runs the installed ml-service model, with every safety check on, on each real lesion sequence. Writes per-lesion results, all 29 measurements per visit, and `results.json`. That file holds AUROC and AUPRC with a participant bootstrap, false alarms among benign lesions, the referral rate and categories by label. With `--prefixes`, it also gives the first visit at which each malignant lesion was flagged or referred. |
| `isic_serial.py` | Real serial dermoscopy that needs no agreement: lesions imaged on 2+ days in the public ISIC archive, dropping any lesion with an image the models trained on. First run: `results/real_followup_isic_2026-12-20/`. |
| `fit_change_flags.py` | Fits the thresholds of the named change flags (`ml_service/app/longitudinal/change_flags.py`) on benign follow-ups, split by participant. Checks false alarms on held-out participants and writes `change_flags.json`. |

## Steps with the UQ dataset

1. A person accepts the UQ data reuse agreement and downloads the data (doi:10.48610/A13DEAF; paper
   doi:10.1038/s41597-025-05880-2). Claude cannot accept the terms.
2. `python training/temporal/real_sequences.py --uq-metadata <metadata.csv> --manifest uq_manifest.csv`.
   The UQ column names in `UQ_COLUMNS` are **guesses**. The script prints the real columns if one is missing.
3. Sim-to-real baseline:
   `python training/temporal/evaluate_real.py --manifest uq_manifest.csv --root <data folder> --model ml_service/models/melanotrack-longitudinal/v2 --prefixes`
4. `python training/temporal/fit_change_flags.py --real training/data/real_eval/visits.csv`. Copy
   `change_flags.json` next to `sequence.json` in the model folder. The ml-service then adds one template sentence
   per fired flag to `change_summary`. Flags never change the risk score or category.
5. Next: fine-tune the sequence networks on UQ training participants (`training/sequence/train_sequence.py` on real
   tokens), then recalibrate the conformal sets on UQ calibration participants.

## Things to keep in mind

- UQ has histopathology for 1,267 lesions but only 30 melanomas. Report melanoma results as counts. Lesions without
  histopathology count as benign, as the dataset description says.
- Six flags at the 95th percentile each fire for about 5 % of benign lesions *each*. On a synthetic check, at least
  one fired for about a quarter of them. Raise `--quantile` (e.g. 0.99) if the any-flag rate matters more.
- The UQ tile images come from 3D total-body photography (`3d_tbp`). The current model refers any non-dermoscopic
  image, so it uses only the dermoscopic visits.
