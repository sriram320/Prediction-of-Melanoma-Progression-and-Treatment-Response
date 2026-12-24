# WP5 results: v2's unfamiliar-image check on images it should and should not accept

Protocol: `training/wp5/PROTOCOL.md` with amendment 1. **A seed-0 sample of the development half**, one image per case; the test half was not read. Images submitted as dermoscopic.
Threshold tau_ood = 15.442 (unchanged). Intervals: 95 %; cluster bootstrap, or Wilson where the count is 0 or all.

| Set | Rejected as unfamiliar | Getting through | Blur/glare | Outline unsure | Passes every image check |
|---|---|---|---|---|---|
| SCIN phone photos (should reject) | 1.6% (0.6%-2.8%; 8/500) | 98.4% (97.2%-99.4%; 492/500) | 2.4% (1.2%-3.8%; 12/500) | 86.2% (83.2%-89.2%; 431/500) | 13.4% (10.4%-16.4%; 67/500) |
| ISIC serial dermoscopy (should accept) | 0.4% (0.0%-1.3%; 1/250) | 99.6% (98.7%-100.0%; 249/250) | 8.0% (3.9%-13.4%; 20/250) | 14.8% (10.1%-20.5%; 37/250) | 78.4% (71.1%-84.3%; 196/250) |
| MILK10k dermoscopy (should accept) | 0.0% (0.0%-1.5%; 0/250) | 100.0% (98.5%-100.0%; 250/250) | 1.2% (0.0%-2.8%; 3/250) | 38.4% (32.4%-44.4%; 96/250) | 60.8% (54.8%-66.8%; 152/250) |

## Would a SCIN photo get a category?

- **B, photo plus a near-copy (upper bound):** 10.8% (8.2%-13.6%; 54/500) of sampled SCIN images; 492 passed the unfamiliar check. By category: routine_monitoring 37, shortened_interval 9, specialist_referral 8.
- Reason codes among the runs: {"ambiguous_prediction": 44, "segmentation_low_confidence": 424, "low_image_quality": 11, "model_disagreement": 53, "registration_uncertain": 54}.
- Two different photos of one case (test A) were not run: the sample has one image per case (amendment 1).
- A single photo never gets a category (baseline only).

## Distance (no threshold chosen from these)

| Set | 5 % | 25 % | 50 % | 75 % | 95 % |
|---|---|---|---|---|---|
| SCIN phone photos (should reject) | 8.49 | 9.65 | 10.57 | 11.81 | 13.81 |
| ISIC serial dermoscopy (should accept) | 6.06 | 7.13 | 8.16 | 9.47 | 11.31 |
| MILK10k dermoscopy (should accept) | 6.76 | 7.51 | 8.55 | 9.65 | 11.55 |

AUROC of the distance, SCIN against ISIC serial 0.851, against MILK10k 0.828.

SCIN getting through, by shot type: AT_AN_ANGLE 98.2% (95.6%-100.0%; 111/113); AT_DISTANCE 97.5% (93.7%-100.0%; 77/79); CLOSE_UP 98.7% (97.4%-99.7%; 304/308).

Upload errors: 0. Full `/infer` check: 30 images matched; clinical-labelled rejected 30.

Licence: SCIN Data Use License (`SCIN_LICENSE.txt`); no SCIN image is committed.
