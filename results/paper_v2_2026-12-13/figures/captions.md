# Figure captions, paper version 2

**Figure 1.** Receiver operating characteristic curves on the 405 test lesions with no known lesion or patient in common with the images used to train or select the image models (151 progressed). Follow-up visits are simulated.

**Figure 2.** Calibration of the sequence model on all 415 test lesions (157 progressed), in ten equal-width bins of predicted risk; the lower panel gives the lesions per bin. Bins with fewer than 10 lesions (0.5–0.9) are noisy. Expected calibration error 0.038, Brier score 0.073. Follow-up visits are simulated.

**Figure 3.** Outcome by lesion type on the 415 test lesions with every website check on: photo quality, unfamiliar image, alignment, outline confidence, missing outline and model uncertainty. Lesions without a category are referred. The model's sets are class-conditional conformal sets, as in website version 2; the counts come from the evaluation code, not the website. Follow-up visits are simulated.

**Figure 4.** Conformal coverage on the test lesions by visit number, with the target of 0.90 and the lower limit of 0.88. The quantiles are fitted on the last visit of each calibration lesion, so earlier visits carry no coverage guarantee. Follow-up visits are simulated. Dashed: one quantile for all lesions, shown for comparison.
