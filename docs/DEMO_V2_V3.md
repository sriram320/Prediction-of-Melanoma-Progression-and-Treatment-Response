# The demo cases with model v2 and model v3

Run on 24 Dec 2026 on the website of branch `demo-latest`, with every existing demo case and no change to any of them. Both models are
research prototypes, not for clinical use.

| Demo case | What it is | v2 result | v2 risk | v3 result | v3 risk |
|---|---|---|---|---|---|
| Simulated Demo One | Melanoma, visits simulated to change | Specialist referral | 0.94 | Shortened interval | 0.0106 |
| Simulated Demo Two | Benign, no suspicious change | Routine monitoring | 0.01 | Routine monitoring | 0.0004 |
| Lakshmi Iyer | Synthetic drawings, no real lesion | No category: visits could not be aligned | not shown (0.99) | Specialist referral | 0.0127 |
| Arjun Shetty | Synthetic drawing, one visit | Baseline only | – | Baseline only | – |

**The two risks are not on the same scale.** v2's risk is simulated progression (specialist referral from 0.39). v3's is an estimated chance of
melanoma (specialist referral from 0.0107). Do not compare the numbers with each other.

- **Simulated Demo One:** v3 is less urgent than v2. Its score, 0.0106, falls in v3's very narrow "shortened interval" band (0.0100 to 0.0107). The
  visits are simulated changes of one photo, which is what v2 was trained on; v3 was trained on real follow-up.
- **Lakshmi Iyer:** v2 withholds a result because it cannot align the drawings. v3 aligns the lesion itself, so it gives one. The pictures are
  drawings, so neither answer says anything about a real lesion.

These four cases show how the website behaves. They do not show which model is better: for that, see `results/v3_2026-12-23/results.md`.
