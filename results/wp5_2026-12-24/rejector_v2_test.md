# WP5 rejector version 2: final test, scored once

Protocol: `training/wp5/PROTOCOL_rejector_v2.md`. Model and cut-off committed before scoring (`frozen_rejector_v2.json`: C = 0.1, cut-off 0.846384).

## DDI photos (should reject)

| Group | Rejected | 95 % interval | Got through | Pass every other check | 95 % interval |
|---|---|---|---|---|---|
| All | 93.0% (610/656) | 91.0%-95.0% | 46 | 2.4% (16/656) | 1.4%-3.7% |
| Skin tone I-II | 91.3% (190/208) | 87.5%-95.2% | 18 | 3.4% (7/208) | 1.4%-5.8% |
| Skin tone III-IV | 93.4% (225/241) | 90.0%-96.3% | 16 | 2.1% (5/241) | 0.4%-4.1% |
| Skin tone V-VI | 94.2% (195/207) | 90.8%-97.1% | 12 | 1.9% (4/207) | 0.5%-3.9% |
| Benign | 92.0% (446/485) | 89.5%-94.2% | 39 | 2.9% (14/485) | 1.4%-4.3% |
| Malignant | 95.9% (164/171) | 92.4%-98.8% | 7 | 1.2% (2/171) | 0.0%-2.9% |

DDI has no patient ID: these intervals are by image and are probably narrower than they should be.
Reasons from the other checks among those that got through: {"low_image_quality": 5, "segmentation_low_confidence": 29}.

## Dermoscopy not used before (should accept)

| Set | Rejected | 95 % interval |
|---|---|---|
| ISIC serial | 0.0% (0/250) | 0.0%-1.5% |
| MILK10k | 1.6% (4/250) | 0.4%-3.2% |
| All dermoscopy | 0.8% (4/500) | 0.2%-1.7% |

AUROC of the score, DDI against dermoscopy: 0.9970.

Training out-of-fold rejected: scin 96.9%, milk_clinical 93.4%, pad 87.6%, serial 0.8%, milk 1.1%.

DDI: Stanford University School of Medicine Dataset Research Use Agreement (accepted 24 Dec 2026). Totals and group results only; no image, metadata row or per-image result is stored or committed.
The website, the classifier, version 1 and every threshold are unchanged.
