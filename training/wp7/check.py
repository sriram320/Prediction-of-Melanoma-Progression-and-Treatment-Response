"""Before the run: the shared-model shortcut in run.py gives exactly the measurements v3 stored. Three calibration lesions; nothing is scored.

    D:\\ml-venv\\Scripts\\python.exe training\\wp7\\check.py
"""
import pickle

import numpy as np
import pandas as pd
import run

OLD = run.REPO / "training" / "data" / "v3"


def same(a, b, where=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (where, a.keys() ^ b.keys())
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif a is None or isinstance(a, (str, bool)):
        assert a == b, (where, a, b)
    else:
        assert np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True), (where, a, b)


if __name__ == "__main__":
    run.init()
    img = pd.read_csv(OLD / "images.csv")
    img = img[(img.split == "calibration") & img.used_by_v3]
    n = img.groupby("lesion_id").day.nunique()
    for lid in n[n == 3].sample(3, random_state=0).index:
        g = img[img.lesion_id == lid].sort_values("isic_id").groupby("day").first().reset_index()
        run.v2.score(lid, "p", g.day.tolist(), g.path.tolist())  # fills the cache, as in the run
        rows = pd.DataFrame(dict(participant_id=g.patient_id, lesion_id=lid, image_path=g.path, days_since_first=g.day, label=g.label, diagnosis=""))
        rec, old = run.measure._X.lesion((lid, rows)), pickle.loads((OLD / "parts" / f"{lid}.pkl").read_bytes())
        for v, p, o in zip(rec["visits"], g.path, old["visits"], strict=True):
            same({**v, **run.safety(p)}, o, lid)
        print(lid, len(g), "visits: identical")
