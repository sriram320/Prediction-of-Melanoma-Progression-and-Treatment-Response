# WP6 results: response to anti-PD-1 treatment

Protocol: `training/wp6/PROTOCOL.md`. Trained on Liu only, frozen and committed, then tested once.

**The model was shown to be better than chance. It was not shown to be better than mutation burden alone.**

**How to read this (added after the test; no number changed).** The first sentence follows the rule fixed in the protocol, but the
evidence is weak. In cross-validation on Liu, the study it was trained on, the model was at chance (0.49). The heaviest
regularisation was chosen, so its weights are close to zero. Neither test study alone excludes chance, and the pooled interval starts
at 0.53. This does not show a useful predictor of response; it needs more patients to confirm or reject.

| Test study | Patients | Responders | Model AUROC (95 %) | Mutation burden alone (95 %) | Difference (95 %) |
|---|---|---|---|---|---|
| Riaz 2017 | 42 | 10 | 0.66 (0.47 to 0.84) | 0.63 (0.44 to 0.81) | +0.03 (-0.15 to +0.25) |
| Hugo 2016 | 26 | 14 | 0.71 (0.48 to 0.90) | 0.66 (0.43 to 0.86) | +0.05 (-0.12 to +0.23) |
| Both (primary) | 68 | 24 | 0.67 (0.53 to 0.80) | 0.63 (0.49 to 0.76) | +0.04 (-0.06 to +0.15) |

Liu, cross-validation: model 0.49 (C = 0.001); mutation burden alone 0.59.

Weights (standardised inputs): log2(TMB + 1) +0.01, IglesiaVincent_CD8 +0.00, Module3_IFN_Score -0.00, MHC_Class_II +0.01, TGFB_Score -0.00.

## Patients

| Study | Patients | Pre-treatment sample | No response recorded | No mutation burden | No expression | Included | Responders | Non-responders |
|---|---|---|---|---|---|---|---|---|
| Liu 2019 | 122 | 121 | 0 | 0 | 0 | 121 | 48 | 73 |
| Riaz 2017 | 64 | 51 | 2 | 7 | 0 | 42 | 10 | 32 |
| Hugo 2016 | 27 | 26 | 0 | 0 | 0 | 26 | 14 | 12 |

Limits: small retrospective studies; inputs are standardised within a study, so the score has no meaning for a single new patient; Hugo has no
patient with stable disease, which makes its test easier. Not connected to the website; not for clinical use.

Data: cBioPortal and CRI iAtlas, Open Database License 1.0; Liu 2019 (PMID 31792460), Riaz 2017 (29033130), Hugo 2016 (26997480).
