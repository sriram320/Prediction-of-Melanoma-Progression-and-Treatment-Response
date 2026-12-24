"""WP4b, after the check: how much of the frozen warning is a source effect? Pool C only, description only (nothing is changed).
The warning was built on pool C, so these shares are somewhat too good."""
import json

import numpy as np
import pandas as pd

from diagnose import WORK, visits
from warn import FROZEN, OUT, Lesions, warned

L, m = Lesions("train"), json.loads(FROZEN.read_text(encoding="utf-8"))
w = warned(m["candidate"], L, m)
src = pd.read_csv(WORK / "images.csv", usecols=["lesion_id", "attribution"]).drop_duplicates("lesion_id").set_index("lesion_id").attribution

order = visits("train").groupby("lesion", sort=True).first().index
s = src.reindex(order).str.split(",").str[0].to_numpy()
rows = []
for name in np.unique(s):
    k = s == name
    a, b = k & (L.y == 1), k & (L.y == 0)
    rows.append(f"| {name} | {w[a].sum()}/{a.sum()} ({w[a].mean():.0%}) | {w[b].sum()}/{b.sum():,} ({w[b].mean():.1%}) |")
text = "\n".join(["# The frozen warning by image source, pool C (description only)", "", __doc__.strip().replace("\n", " "), "",
                  "| Source | Melanoma flagged | Benign flagged |", "|---|---|---|", *rows, ""])
(OUT / "by_source_pool_c.md").write_text(text, encoding="utf-8")
print(text)
