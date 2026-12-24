"""How far the published six-month plan can stand in for real dates (PROTOCOL.md, "Time between visits").

Calibration lesions from Queensland that are also in the archive: they have a real day number (ISIC) and a visit number (archive).
v3 and the wp4b warning are run twice, once with each, and the answers compared. No label is used and nothing is chosen from the result.

    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\timing.py <matches.pkl>
"""
import copy
import pickle
import sys

import numpy as np
import pandas as pd
from models import REPO, WORK, v3, wp4b

STEP = 365.25 / 2   # days between planned visits (Ghahari et al. 2025: "every six months")


def main():
    r = pd.read_pickle(sys.argv[1])
    r = r[(r["diff"] <= 0.5) & r.file.str.contains(r"_visit\d")]
    r["v"] = r.file.str.extract(r"_visit(\d+)")[0].astype(int)
    r["patient"] = r.file.str.split("_").str[0]
    pv = r.groupby(["patient", "v"]).day.median().reset_index().sort_values(["patient", "v"])
    pv["gap"], pv["plan"] = pv.groupby("patient").day.diff(), pv.groupby("patient").v.diff() * STEP
    g = pv.dropna()
    e = g.gap - g.plan
    print(f"{r.patient.nunique()} patients, {len(g)} gaps between visits. Real minus planned days: median {e.median():.0f}, middle half {e.quantile(.25):.0f} to {e.quantile(.75):.0f}, "
          f"middle 90 % {e.quantile(.05):.0f} to {e.quantile(.95):.0f}; within 60 days {(e.abs() <= 60).mean():.0%}; real order reversed {(g.gap < 0).sum()}")
    img = pd.read_csv(WORK / "images.csv")
    img = img[(img.split == "calibration") & img.used_by_v3]
    num = r.set_index("isic_id").v
    first = img.sort_values("isic_id").groupby(["lesion_id", "day"]).isic_id.first().reset_index()
    first["v"] = first.isic_id.map(num[~num.index.duplicated()])
    ok = first.groupby("lesion_id").v.agg(lambda s: s.notna().all() and s.is_monotonic_increasing and s.is_unique)
    ids = ok[ok].index
    real = [pickle.loads((WORK / "parts" / f"{i}.pkl").read_bytes()) for i in ids]
    plan = copy.deepcopy(real)
    look = first.set_index(["lesion_id", "day"]).v
    for rec in plan:
        for x in rec["visits"]:
            x["day"] = float((look[(rec["lesion_id"], x["day"])]) * STEP)
    a, b = v3(real), v3(plan)
    flag = lambda t: t.outcome.isin(["shortened", "specialist"])  # noqa: E731
    print(f"v3: {len(a)} lesions; same answer {(a.outcome == b.outcome).mean():.2%} ({(a.outcome != b.outcome).sum()} differ); flagged {flag(a).sum()} real, {flag(b).sum()} plan; largest risk change {np.nanmax(np.abs(a.risk - b.risk)):.4f}")
    a, b = wp4b(real).set_index("lesion_id"), wp4b(plan).set_index("lesion_id")
    print(f"wp4b: {len(a)} lesions; same answer {(a.warned == b.warned.reindex(a.index)).mean():.2%} ({(a.warned != b.warned.reindex(a.index)).sum()} differ); warned {a.warned.sum()} real, {b.warned.sum()} plan; not judged {(~a.judged.astype(bool)).sum()}")


if __name__ == "__main__":
    main()
