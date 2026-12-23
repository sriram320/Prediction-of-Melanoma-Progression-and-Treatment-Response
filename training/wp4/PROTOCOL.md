# WP4 protocol: change flags refitted on real, lesion-centred follow-up (objective O4)

Written 23 Dec 2026 on branch `wp4-flags`, before any threshold was fitted. No test lesion is read; nothing in v2,
v3 or the website changes.

## Flags
These are the six flags of `vyshnavi/melanotrack_addons/change_flags.py`, imported unchanged:
- enlargement;
- asymmetric growth;
- border irregularity;
- new colour;
- blue-grey area;
- darkening.

Each flag compares the latest visit with the baseline, using `change_vector()`, and fires when the change is above its
threshold. Each threshold is set with `fit_thresholds()` at the 95th percentile of the same change in benign lesions,
never below 0.5 for "new colour".

## Measurements (v3's saved per-visit measurements; nothing is re-measured)
- **Source:** `training/data/v3/parts/<lesion>.pkl`, written by v3's `measure.py` with Vyshnavi's lesion-centred
  extraction. Each visit's lesion is cropped around its own outline (side = 2 × the equivalent diameter, 256 px), and
  `feats` are measured on that crop.
- **Asymmetry, border, colours, blue-grey and dark share:** taken directly from `feats` (`asymmetry`, `radial_cv`,
  `n_colours`, `blue_gray_frac`, `dark_frac`).
- **Enlargement:** a lesion-centred crop removes size by construction, so `eq_diameter` in the crop does not change.
  Instead, size is the lesion's share of the picture: `eq_diameter` := √`area_frac`, so `change_vector()` gives the log
  ratio of the diameter relative to the picture per year. Zoom differences between visits confound this, as noted in
  Vyshnavi's `align.py`.
- **Pairs:**
  - baseline = the first visit with a lesion found and measured;
  - latest = the last such visit;
  - 2 or more such visits are needed;
  - months = days between them / 30.44.
- **Alignment:** a pair counts as aligned when the latest visit's `change_base.align_ok` = 1 and the baseline is
  visit 1. That is v3's alignment check, against the first visit.

## Fit and check
- **Fit:** benign lesions of pool C, the v3 training set. Pool C images were seen by the image classifier, but the
  flags do not use the classifier.
- **Check:** all calibration lesions, benign and melanoma. Calibration is not used for fitting.
- **Reported, per flag and for "any flag":**
  - the benign rate (target about 5 % per flag);
  - the melanoma rate;
  - both with 95 % patient-bootstrap intervals (2,000 resamples, seed 0);
  - all calibration pairs, and aligned pairs only.
- **Also reported:**
  - the AUROC of each flag's continuous change value, melanoma against benign, on calibration;
  - the in-sample benign rate in pool C.

## Output
- `results/wp4_2026-12-24/` with `results.json`, `results.md` and `change_flags.json`. The thresholds are **not**
  installed into any model folder; the user decides.
- Run unattended by `training/overnight/run_overnight.ps1`.
