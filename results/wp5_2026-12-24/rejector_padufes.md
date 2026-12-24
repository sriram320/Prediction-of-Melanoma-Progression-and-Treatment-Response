# WP5 rejector on PAD-UFES-20 (independent, scored once)

Protocol: `training/wp5/PROTOCOL_rejector.md`, note of 24 Dec. Same frozen model and cut-off (0.652168); nothing fitted. Smartphone close-up photos of skin lesions, all "should reject".

2,298 images, 1,373 patients. Intervals: 95 %, by patient.

| Diagnosis | Rejected | 95 % interval | Got through | Pass every other check |
|---|---|---|---|---|
| **All** | 35.8% (822/2,298) | 33.7%-38.0% | 1,476 | 694 |
| Basal cell carcinoma | 27.2% (230/845) | 24.2%-30.2% | 615 | 295 |
| Melanoma, NOS | 17.3% (9/52) | 7.4%-28.6% | 43 | 31 |
| Nevus | 48.4% (118/244) | 41.8%-55.2% | 126 | 77 |
| Seborrheic keratosis | 25.1% (59/235) | 19.8%-30.6% | 176 | 94 |
| Solar or actinic keratosis | 47.9% (350/730) | 44.0%-51.9% | 380 | 127 |
| Squamous cell carcinoma, NOS | 29.2% (56/192) | 22.2%-36.6% | 136 | 70 |

Reasons from the other checks among those that got through: {"segmentation_low_confidence": 750, "low_image_quality": 40, "out_of_distribution": 1}.

The website, the classifier, the rejector and every threshold are unchanged. No image is committed.
