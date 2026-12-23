# WP4 results: change flags refitted on real, lesion-centred follow-up

Protocol: `training/wp4/PROTOCOL.md`. Fitted on pool C benign lesions; checked on calibration lesions. No test lesion read.

Fitted on 6,608 benign pairs (585 patients).

| Flag | Threshold | Pool C benign (in sample) |
|---|---|---|
| enlargement | 0.2414 | 5.0% |
| asymmetric_growth | 0.04261 | 5.0% |
| border_irregularity | 0.07454 | 5.0% |
| new_colour | 1 | 0.5% |
| blue_grey_area | 0 | 0.0% |
| darkening | 0.03562 | 5.0% |

## Calibration, all pairs: 3,101 pairs, 22 melanomas

| Flag | Benign flagged | Melanoma flagged | AUROC of the change value |
|---|---|---|---|
| enlargement | 8.5% (7.0%-10.3%; 261/3079) | 4.5% (0.0%-18.2%; 1/22) | 0.531 |
| asymmetric_growth | 5.7% (4.8%-6.8%; 176/3079) | 4.5% (0.0%-18.8%; 1/22) | 0.309 |
| border_irregularity | 5.5% (4.6%-6.5%; 170/3079) | 0.0% (0.0%-0.0%; 0/22) | 0.380 |
| new_colour | 0.5% (0.3%-0.8%; 16/3079) | 0.0% (0.0%-0.0%; 0/22) | 0.537 |
| blue_grey_area | 0.8% (0.4%-1.2%; 24/3079) | 4.5% (0.0%-18.8%; 1/22) | 0.521 |
| darkening | 5.4% (4.2%-7.0%; 166/3079) | 4.5% (0.0%-18.8%; 1/22) | 0.582 |
| any_flag | 19.1% (16.7%-21.9%; 588/3079) | 18.2% (3.6%-43.8%; 4/22) |  |

## Calibration, aligned pairs: 2,785 pairs, 20 melanomas

| Flag | Benign flagged | Melanoma flagged | AUROC of the change value |
|---|---|---|---|
| enlargement | 5.6% (4.5%-7.2%; 156/2765) | 0.0% (0.0%-0.0%; 0/20) | 0.551 |
| asymmetric_growth | 3.3% (2.5%-4.1%; 91/2765) | 5.0% (0.0%-20.0%; 1/20) | 0.308 |
| border_irregularity | 3.7% (2.9%-4.4%; 101/2765) | 0.0% (0.0%-0.0%; 0/20) | 0.392 |
| new_colour | 0.5% (0.2%-0.7%; 13/2765) | 0.0% (0.0%-0.0%; 0/20) | 0.518 |
| blue_grey_area | 0.3% (0.1%-0.6%; 9/2765) | 5.0% (0.0%-20.0%; 1/20) | 0.524 |
| darkening | 5.3% (4.0%-6.8%; 147/2765) | 5.0% (0.0%-20.0%; 1/20) | 0.601 |
| any_flag | 15.3% (13.2%-17.8%; 423/2765) | 15.0% (0.0%-40.0%; 3/20) |  |

Limits: few calibration melanomas, so melanoma rates have wide intervals; enlargement is relative to the
picture and is confounded by zoom; the thresholds are not installed anywhere.
