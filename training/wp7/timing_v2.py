"""timing.py for v2: 120 random calibration lesions (seed 0), real day numbers against the six-month plan.

    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\timing_v2.py <matches.pkl>
"""
import sys
from multiprocessing import Pool

import pandas as pd
import v2

STEP = 365.25 / 2


def job(j):
    lid, pid, days, plan, paths = j
    a, b = v2.score(lid, pid, days, paths), v2.score(lid, pid, plan, paths)
    return a["outcome"], b["outcome"], a["risk"], b["risk"]


def main():
    r = pd.read_pickle(sys.argv[1])
    r = r[(r["diff"] <= 0.5) & r.file.str.contains(r"_visit\d")]
    num = r.assign(v=r.file.str.extract(r"_visit(\d+)")[0].astype(int)).drop_duplicates("isic_id").set_index("isic_id").v
    img = pd.read_csv(v2.REPO / "training/data/v3/images.csv")
    img = img[(img.split == "calibration") & img.used_by_v3].sort_values("isic_id").groupby(["lesion_id", "day"]).first().reset_index()
    img["v"] = img.isic_id.map(num)
    ok = img.groupby("lesion_id").v.agg(lambda s: s.notna().all() and s.is_monotonic_increasing and s.is_unique)
    ids = ok[ok].sample(120, random_state=0).index
    jobs = [(i, str(g.patient_id.iloc[0]), g.day.tolist(), (g.v * STEP).tolist(), g.path.tolist()) for i, g in img[img.lesion_id.isin(ids)].groupby("lesion_id")]
    with Pool(6, initializer=v2.init) as p:
        t = pd.DataFrame(p.imap_unordered(job, jobs), columns=["a", "b", "ra", "rb"])
    print(f"v2: {len(t)} lesions; same answer {(t.a == t.b).mean():.1%} ({(t.a != t.b).sum()} differ); answered {(t.a != 'no category').sum()} real, {(t.b != 'no category').sum()} plan; "
          f"risk change median {(t.ra - t.rb).abs().median():.4f}, largest {(t.ra - t.rb).abs().max():.4f}")


if __name__ == "__main__":
    main()
