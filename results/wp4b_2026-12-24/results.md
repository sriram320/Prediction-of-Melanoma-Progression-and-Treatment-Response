# WP4b results: one noise-aware change warning

Protocol: `training/wp4b/PROTOCOL.md`. Built on pool C, frozen and committed, then checked once on the calibration lesions.
**These lesions were used before** (v3's fitting, WP4's check), so this is not a new independent test. The v3 test lesions were not read.

## PASSED

- Melanomas flagged at least twice as often: yes (ratio 5.9)
- 95 % interval of the difference above zero: yes
- At most 10 % of benign lesions flagged: yes

| Lesions | Melanoma flagged | Benign flagged | Difference |
|---|---|---|---|
| **All** | 50.0% (11/22; 26.7% to 68.4%) | 8.5% (262/3,079; 7.1% to 10.1%) | +41.5% (+17.6% to +59.7%) |
| 2 visits | 52.6% (10/19; 26.6% to 73.3%) | 9.3% (94/1,008; 7.0% to 12.0%) | +43.3% (+17.2% to +64.5%) |
| 3 visits | 0.0% (0/1; 0.0% to 0.0%) | 5.6% (37/664; 3.6% to 7.8%) | -5.6% (-7.7% to -3.6%) |
| 4+ visits | 50.0% (1/2; 0.0% to 100.0%) | 9.3% (131/1,407; 6.9% to 11.9%) | +40.7% (-11.1% to +92.3%) |

**How to read this (added after the check; no number changed).**
- **Part of the effect comes from the image source.** On pool C (`by_source_pool_c.md`) the warning flags 47 % of melanomas and 25 % of benign lesions from
  Memorial Sloan Kettering, the source of 30 of the 40 melanomas, against about 6 % of benign lesions from the two others. Within that one source the ratio
  is 1.9, not 5.9, and the 10 % limit is not kept.
- **Half of the melanomas get no warning,** and 11 of the 273 warnings (4 %) were melanomas. No warning never means that a lesion is safe.
- By number of visits only the group with two visits has enough melanomas (19) to say anything. The interval for one melanoma out of one is meaningless.
- A new set of lesions, best from one hospital, is needed before this warning can be trusted.

Could not be judged because the photos do not line up (counted as not flagged): 2 melanomas, 314 benign.

Warning used: candidate B. Cross-validation on pool C: melanoma 37.5%, benign 7.4%.
WP4's six warnings on the same lesions: melanoma 18.2 %, benign 19.1 %.

Intervals: 95 %, 2,000 resamples of patients.
