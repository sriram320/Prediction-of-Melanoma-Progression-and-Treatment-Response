# Treatment response (Week 14 module M7, research)

Estimates how a treated lesion is responding from its serial images. The inference code is
`ml_service/app/longitudinal/treatment.py`, so training and the ml-service compute the same features.

**Status: synthetic only.** No real treated-lesion images exist in this project yet, so the model is trained on a
synthetic cohort that follows the Week 14 report's design. Its numbers test the code, not clinical performance.
The model file is **not** installed by default, and without it the ml-service keeps returning `pending`. The website's
"Future work" note is unchanged.

| File | What it does |
|---|---|
| `simulate_cohort.py` | 160 synthetic patients with one cutaneous melanoma lesion each, on immunotherapy or targeted therapy. Visits at weeks 0-24. Five courses: responder, stable, progressor, pseudo-progressor and acquired resistance. Writes the per-visit measurements the image pipeline produces. |
| `train_treatment.py` | One L2 logistic regression (C = 0.5) for P(response at week 24) that works at every visit, plus ridge regression for the week-24 % change. 5-fold CV by patient, repeated 5 times. Reports AUROC per week against a size-only rule and a therapy-only model, and what each course is called at each week. Writes `treatment.json`, `results.json` and `results.md`. |

```bash
python training/treatment/train_treatment.py                      # synthetic cohort -> training/data/treatment/
python training/treatment/train_treatment.py --cohort real.csv    # same columns as simulate_cohort.py
```

## Output categories (contract `TreatmentResponse`)

| Category | When |
|---|---|
| `pending` | No `treatment.json` installed (default). Treatment is an excision or biopsy. No visit on or before the start, or the last visit is under 3 weeks after it. The probability falls between the two thresholds. Growth under immunotherapy before week 12, which may be pseudo-progression. |
| `progression` | Longest diameter up 20 % or more from its smallest size since treatment (RECIST 1.1 progression). |
| `favourable` | P(response) at or above the threshold where out-of-fold precision is at least 0.90. |
| `persistent` | P(response) at or below the threshold where out-of-fold precision for non-response is at least 0.90. |

Response = longest diameter down 30 % or more at week 24 (RECIST 1.1-inspired, as in Week 14). Redness is `da_skin`
(lesion a* minus surrounding skin), which is less sensitive to lighting than the lesion's own a*.

## Synthetic results (`results/treatment_synthetic_2026-12-20/`)

Week-6 AUROC is 0.928 (0.886-0.965), against 0.836 for size change alone and 0.518 for therapy alone. It rises to
0.980 at week 20. At week 20, 7 of 11 acquired-resistance cases are `progression`. About half were `favourable` at
weeks 9-12, which is why the estimate is re-made at every visit. Pseudo-progressors are mostly `pending` or
`persistent` at weeks 3-6 and `favourable` from week 12. These are the generator's numbers, not clinical ones.

## Known limits

- With 6 % measurement noise per visit, the 20 % progression rule fires for 5 of 35 stable lesions by week 20.
  RECIST also needs a 5 mm absolute increase, which needs a pixel size in mm. The contract does not carry one yet.
- LDH and ECOG (Week 14 inputs) are not used: the contract has no field for them.
- Real data needs treated lesions photographed at baseline and during therapy, with an outcome. That means a
  clinical partner and ethics approval.
