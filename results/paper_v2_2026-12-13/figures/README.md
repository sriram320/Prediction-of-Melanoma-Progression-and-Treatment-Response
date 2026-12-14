# Figures, paper version 2

All follow-up visits are simulated; none of these figures shows clinical performance. Paths are relative to `results/paper_v2_2026-12-13/`. Drawn by `training/sequence/paper_v2/figures/make_figures.py`; `per_lesion_scores.csv` comes from `save_scores.py` in the same folder. Captions are in `captions.md`.

Widths are for IEEE columns: figures 1, 2 and 4 are 3.5 in, figure 3 is 7.16 in; all text is 8 pt; PNG files are 300 dpi.

## fig1_roc.png / .svg

| Plotted value | Value | Source |
|---|---|---|
| Sequence model: AUROC in the legend | 0.959 | `results.json` `clean_v2.sequence.auroc` |
| Sequence model: curve | 56 points | `per_lesion_scores.csv` `progressed`, `sequence_risk`, rows with `without_overlap` |
| Single visit: AUROC in the legend | 0.682 | `results.json` `clean_v2.single_main.auroc` |
| Single visit: curve | 176 points | `per_lesion_scores.csv` `progressed`, `single_visit_log_odds`, rows with `without_overlap` |
| Growth rule: AUROC in the legend | 0.737 | `results.json` `clean_v2.growth.auroc` |
| Growth rule: curve | 122 points | `per_lesion_scores.csv` `progressed`, `growth_score`, rows with `without_overlap` |

## fig2_calibration.png / .svg

| Plotted value | Value | Source |
|---|---|---|
| Calibration error | 0.038 | `results.json` `item1_v2.sequence.ece` |
| Bin 0.0–0.1: mean predicted, observed, lesions | 0.0274, 0.0448, 201 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.1–0.2: mean predicted, observed, lesions | 0.1456, 0.0741, 27 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.2–0.3: mean predicted, observed, lesions | 0.2589, 0.2941, 17 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.3–0.4: mean predicted, observed, lesions | 0.3554, 0.4615, 13 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.4–0.5: mean predicted, observed, lesions | 0.4457, 0.4000, 15 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.5–0.6: mean predicted, observed, lesions | 0.5325, 0.6000, 5 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.6–0.7: mean predicted, observed, lesions | 0.6494, 0.2500, 4 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.7–0.8: mean predicted, observed, lesions | 0.7517, 0.6667, 9 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.8–0.9: mean predicted, observed, lesions | 0.8455, 1.0000, 6 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |
| Bin 0.9–1.0: mean predicted, observed, lesions | 0.9928, 0.9576, 118 | `per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows) |

## fig3_safety_counts.png / .svg

| Plotted value | Value | Source |
|---|---|---|
| melanoma, changing: specialist, shortened, routine, no category (total) | 32, 0, 0, 29 (61) | `results.json` `item3.v2.all_checks."melanoma, changing"` |
| melanoma, no visible change: specialist, shortened, routine, no category (total) | 2, 2, 4, 9 (17) | `results.json` `item3.v2.all_checks."melanoma, no visible change"` |
| benign, suspicious change: specialist, shortened, routine, no category (total) | 44, 1, 0, 34 (79) | `results.json` `item3.v2.all_checks."benign, suspicious change"` |
| benign, no suspicious change: specialist, shortened, routine, no category (total) | 7, 8, 155, 88 (258) | `results.json` `item3.v2.all_checks."benign, no suspicious change"` |

## fig4_coverage_by_visit.png / .svg

| Plotted value | Value | Source |
|---|---|---|
| Class-conditional (chosen): coverage after visit 2 (n) | 0.8217 (415) | `results.json` `item2.v2.test_class_conditional.per_visit_by_visit_number.2` |
| Class-conditional (chosen): coverage after visit 3 (n) | 0.8993 (298) | `results.json` `item2.v2.test_class_conditional.per_visit_by_visit_number.3` |
| Class-conditional (chosen): coverage after visit 4 (n) | 0.9424 (191) | `results.json` `item2.v2.test_class_conditional.per_visit_by_visit_number.4` |
| Class-conditional (chosen): coverage after visit 5 (n) | 0.9375 (96) | `results.json` `item2.v2.test_class_conditional.per_visit_by_visit_number.5` |
| Marginal: coverage after visit 2 (n) | 0.7711 (415) | `results.json` `item2.v2.test_marginal.per_visit_by_visit_number.2` |
| Marginal: coverage after visit 3 (n) | 0.8792 (298) | `results.json` `item2.v2.test_marginal.per_visit_by_visit_number.3` |
| Marginal: coverage after visit 4 (n) | 0.9215 (191) | `results.json` `item2.v2.test_marginal.per_visit_by_visit_number.4` |
| Marginal: coverage after visit 5 (n) | 0.9271 (96) | `results.json` `item2.v2.test_marginal.per_visit_by_visit_number.5` |
| Target line | 0.90 | `results.json` `frozen.conformal.target` |
| Floor line | 0.88 | `results.json` `frozen.conformal.target` − `frozen.conformal.tolerance` |
