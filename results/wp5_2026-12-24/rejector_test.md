# WP5 rejector: test half, scored once

Protocol: `training/wp5/PROTOCOL_rejector.md`. Frozen before scoring: `training/wp5/frozen_rejector.json` (C = 0.01, cut-off 0.652168, training out-of-fold rejected: scin 98.0%, serial 0.9%, milk 1.0%).

| Test images | Rejected | 95 % interval |
|---|---|---|
| SCIN phone photos (should reject) | 98.6% (493/500) | 97.4%-99.6% |
| ISIC serial dermoscopy (should accept) | 0.0% (0/250) | 0.0%-1.5% |
| MILK10k dermoscopy (should accept) | 1.2% (3/250) | 0.0%-2.8% |
| All dermoscopy | 0.6% (3/500) | 0.0%-1.4% |

AUROC of the score, SCIN against dermoscopy: 0.9996.

SCIN photos that got through: 7 of 500. Of these, **3 pass every other image check** (unfamiliar-image distance, blur or glare, lesion found, outline confidence). Reasons on the others: {"low_image_quality": 3, "segmentation_low_confidence": 4}.

The website, the classifier and every existing threshold are unchanged. No image is committed.
