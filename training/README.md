# MelanoTrack · Model training

This folder trains the real model that replaces the platform's mock (`ml_service`, `MODEL_ADAPTER=mock`). It follows
the team's design documents (Week 5 to 9) and reuses the team's code.

| Folder | What it is |
|---|---|
| `melanotrack_ml/` | The team's Week 5-9 code and results (segmentation, registration, features, sequence simulator, temporal models). See its README. |
| `melanotrack_ml/splits/isic2017_splits.csv` | The ISIC 2017 split used everywhere: the 430 test images of Weeks 5-9 (81 melanomas), plus train/validation split by near-duplicate group. Built by `melanotrack_ml/scripts/make_splits.py`. |
| `notebooks/` | Google Colab notebooks, one per training step. Edit the `.py` file, then rebuild the `.ipynb`. |
| `sequence/` | Step 3, run on the laptop CPU (no GPU needed): `fetch_images.py` → `build_sequences.py` → `train_sequence.py`. Working files go to `data/sequence/` (git-ignored). |
| `temporal/` | Real serial images: manifest format and UQ converter, evaluation of the installed model on real follow-up, change-flag thresholds fitted on benign follow-ups. See its README. |
| `treatment/` | Treatment response (Week 14 M7), trained on a SYNTHETIC cohort for now; not installed by default. See its README. |
| `tools/build_notebooks.py` | Builds `notebooks/*.ipynb` from `notebooks/*.py` and checks every cell compiles. |

## The steps (Week 6 design)

| Step | Module | Model | Data | Status |
|---|---|---|---|---|
| 1 | M3 segmentation | U-Net, ResNet-34 encoder, 512 px, 8-way TTA confidence | ISIC 2017 + ISIC 2018 Task 1 | Trained (0.1.0): test Dice 0.907 vs 0.900 in Week 5 · `01_segmentation_unet.ipynb` |
| 2 | M5 per-visit encoder | EfficientNet-B3 fine-tuned at 300 px on 9 diagnoses: calibrated melanoma probability, 256-d embedding, Mahalanobis OOD statistics, Grad-CAM | ISIC 2017 splits + ISIC 2019 (HAM10000, BCN20000, MSK) + ISIC 2020; copies of ISIC 2017 images removed, split by lesion/patient | Trained (0.1.0): ISIC 2017 test AUROC 0.870 vs 0.802 best in Week 9 · `02_classifier_effnet.ipynb` |
| 3 | M7/M8/M11 sequence model | Five GRU-128 + attention networks over the step 2 embeddings and the 29 measurements, focal loss, temperature scaling, conformal set, disagreement limit | **Simulated** follow-up of 2,215 ISIC lesions the classifier never trained on; real serial dermoscopy when access is granted | Trained (0.1.0): AUROC 0.961 vs 0.684 for a single image, on simulated follow-up of the ISIC 2017 test lesions · `sequence/` |
| 4 | Packaging | ONNX models + `ml_service/app/adapters/longitudinal.py`, tests, model card | | Done: see `model_integration.md` §4c for how to switch the website to it |

Registration (M4, skin-anchored SIFT) and the 29 descriptors (M5) are classical code from `melanotrack_ml/src/`
and need no training. Real serial data: the University of Queensland's longitudinal dermoscopy dataset
(*Scientific Data* 2025, doi:10.1038/s41597-025-05880-2) needs an access request; the Basel SDDI sets are restricted.

## Running a notebook in Colab

1. The notebooks clone this repository from GitHub, so the `training/` folder must be pushed first.
2. In Colab: *File → Open notebook → GitHub*, paste the repository URL, open `training/notebooks/<notebook>.ipynb`
   (or upload the `.ipynb` file).
3. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. Allow Google Drive access when asked.
4. Optional first run: set `QUICK_RUN = True` in the first code cell (about 5-10 minutes) to check everything works.
5. Notebook 02 downloads about 35 GB the first time. To save free GPU time, prepare the data on a CPU runtime with
   `PREPARE_ONLY = True` (it stops on purpose with a message when done), then set it back to `False`, switch to a
   T4 GPU and *Run all* again.

Everything a notebook produces goes to Google Drive, never to GitHub:

```text
MyDrive/melanotrack/
  data/          resized copies of the public datasets (made once, reused by later sessions)
  checkpoints/   training checkpoints (a disconnected session resumes from last.pt)
  models/melanotrack-longitudinal/<version>/   exported ONNX models + JSON metadata and metrics
```

To use a trained model on the laptop, copy `models/melanotrack-longitudinal/<version>/` from Drive into
`ml_service/models/melanotrack-longitudinal/<version>/` (git-ignored).

## Rules

- Never commit weights (`*.pt`, `*.onnx`), datasets or checkpoints. `.gitignore` blocks them.
- Never upload hospital or patient data to Colab or Drive. Training uses public research datasets only.
- The public datasets are licensed for research use (mostly CC BY-NC). A model trained on them is a research
  prototype: the platform keeps a "not for clinical use" watermark when it is active.
- Keep the 430-image test set untouched for final scores only; tune thresholds on the validation split.

## Changes to the team's code

`melanotrack_ml/` is a copy of the team's Week 5-9 code. Changes so far:

- `src/data.py`, `src/unet.py`: the hard-coded `/home/claude/...` paths can be overridden with `MELANO_ISIC_ROOT`,
  `MELANO_META_ROOT`, `MELANO_CACHE` and `MELANO_WEIGHTS`. The scripts still contain the original paths.
- `src/unet.py`: without a local weights file, the encoder downloads timm's default ImageNet weights (for ResNet-34 the
  same `a1` checkpoint the team used).
- `splits/isic2017_splits.csv` and `scripts/make_splits.py`: today's scikit-learn does not reproduce the original
  split, so the saved 430 test ids are used and train/validation is re-split by near-duplicate group (seed 0).
