# Treatment response, out-of-fold (synthetic (simulate_cohort.py, seed 0))

SYNTHETIC data: these numbers check the code, not clinical performance.

160 patients, 69 responders (>= 30 % smaller at week 24). 5-fold CV by patient x 5.

| Week | Patients | AUROC model (95 % CI) | Size only | Therapy only | MAE week-24 change |
|---|---|---|---|---|---|
| 3 | 143 | 0.911 (0.861-0.956) | 0.770 | 0.499 | 0.268 |
| 6 | 160 | 0.928 (0.886-0.965) | 0.836 | 0.518 | 0.212 |
| 9 | 160 | 0.951 (0.916-0.980) | 0.904 | 0.518 | 0.161 |
| 12 | 160 | 0.968 (0.942-0.988) | 0.933 | 0.518 | 0.123 |
| 16 | 160 | 0.976 (0.954-0.992) | 0.961 | 0.518 | 0.107 |
| 20 | 160 | 0.980 (0.961-0.995) | 0.976 | 0.518 | 0.102 |

Thresholds: favourable >= 0.667, persistent <= 0.495. 91% of assessments get a category; favourable-vs-not agrees with the week-24 outcome in 90.5%.

## Category by course and week

|                             |   favourable |   persistent |   progression |   pending |
|:----------------------------|-------------:|-------------:|--------------:|----------:|
| ('acquired_resistance', 3)  |            5 |            4 |             0 |         1 |
| ('acquired_resistance', 6)  |            3 |            2 |             0 |         6 |
| ('acquired_resistance', 9)  |            5 |            2 |             0 |         4 |
| ('acquired_resistance', 12) |            6 |            3 |             0 |         2 |
| ('acquired_resistance', 16) |            3 |            7 |             1 |         0 |
| ('acquired_resistance', 20) |            1 |            3 |             7 |         0 |
| ('progressor', 3)           |            0 |           30 |             3 |         2 |
| ('progressor', 6)           |            0 |           26 |             5 |        11 |
| ('progressor', 9)           |            0 |           15 |            13 |        14 |
| ('progressor', 12)          |            0 |            7 |            33 |         2 |
| ('progressor', 16)          |            0 |            6 |            36 |         0 |
| ('progressor', 20)          |            0 |            2 |            40 |         0 |
| ('pseudo_progressor', 3)    |            2 |            2 |             0 |         4 |
| ('pseudo_progressor', 6)    |            2 |            5 |             0 |         3 |
| ('pseudo_progressor', 9)    |            4 |            6 |             0 |         0 |
| ('pseudo_progressor', 12)   |            8 |            1 |             0 |         1 |
| ('pseudo_progressor', 16)   |            9 |            1 |             0 |         0 |
| ('pseudo_progressor', 20)   |            9 |            1 |             0 |         0 |
| ('responder', 3)            |           34 |           12 |             0 |         9 |
| ('responder', 6)            |           51 |            7 |             0 |         4 |
| ('responder', 9)            |           57 |            4 |             0 |         1 |
| ('responder', 12)           |           56 |            2 |             0 |         4 |
| ('responder', 16)           |           55 |            3 |             1 |         3 |
| ('responder', 20)           |           47 |            8 |             0 |         7 |
| ('stable', 3)               |            0 |           33 |             0 |         2 |
| ('stable', 6)               |            0 |           34 |             0 |         1 |
| ('stable', 9)               |            0 |           33 |             1 |         1 |
| ('stable', 12)              |            0 |           33 |             1 |         1 |
| ('stable', 16)              |            0 |           32 |             2 |         1 |
| ('stable', 20)              |            0 |           30 |             5 |         0 |
