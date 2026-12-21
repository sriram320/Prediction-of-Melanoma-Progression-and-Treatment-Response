"""Fits the change-flag thresholds (vyshnavi/melanotrack_addons/change_flags.py) on benign follow-ups and checks them.

Sources:
  --real visits.csv   from evaluate_real.py (label 0 = benign follow-up, 1 = malignant). Preferred.
  --simulated visits.npz   from training/sequence/build_sequences.py ('calm' sequences of benign lesions). The
                           thresholds then describe the simulator, not patients; use only to try the code.

Benign lesions are split by participant: thresholds are fitted on 70 % of participants and the false-alarm rate is
checked on the other 30 %, with the malignant lesions' flag rate beside it. Writes change_flags.json, to copy into the
installed model folder next to sequence.json once you are happy with it.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml_service"))
sys.path.insert(0, str(REPO / "vyshnavi"))
from melanotrack_addons.change_flags import FLAGS, ChangeFlags, change_vector, fit_thresholds  # noqa: E402
from app.longitudinal.tokens import FEATURES  # noqa: E402

DAYS_PER_MONTH = 30.44


def from_real(path: Path) -> pd.DataFrame:
    v = pd.read_csv(path)
    v = v[v.measured.astype(bool)].sort_values(["lesion_id", "days"])
    out = []
    for lid, g in v.groupby("lesion_id"):
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[-1]
        out.append(dict(lesion_id=lid, participant=str(g.participant_id.iloc[0]), label=g.label.iloc[0],
                        days=[int(a.days), int(b.days)], base=a[FEATURES].to_dict(), latest=b[FEATURES].to_dict()))
    return pd.DataFrame(out)


def from_simulated(path: Path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=False)
    df = pd.DataFrame({k: z[k] for k in ("image_id", "version", "melanoma", "month", "measured", "group")})
    feats = z["feats"]
    out = []
    for (iid, ver), g in df[df.measured].groupby(["image_id", "version"]):
        if len(g) < 2:
            continue
        g = g.sort_values("month")
        i, j = g.index[0], g.index[-1]
        label = int(ver == "prog" or g.melanoma.iloc[0] == 1)
        out.append(dict(lesion_id=f"{iid}|{ver}", participant=str(g.group.iloc[0]), label=label,
                        days=[0, int((g.month.iloc[-1] - g.month.iloc[0]) * DAYS_PER_MONTH)],
                        base=dict(zip(FEATURES, map(float, feats[i]))), latest=dict(zip(FEATURES, map(float, feats[j])))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--real", type=Path)
    src.add_argument("--simulated", type=Path)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=REPO / "training" / "data" / "change_flags")
    a = ap.parse_args()
    pairs = from_real(a.real) if a.real else from_simulated(a.simulated)
    pairs["change"] = [change_vector(b, l, (d[1] - d[0]) / DAYS_PER_MONTH) for b, l, d in zip(pairs.base, pairs.latest, pairs.days)]

    rng = np.random.default_rng(0)
    parts = pairs.participant.unique()
    fit_parts = set(rng.choice(parts, int(0.7 * len(parts)), replace=False))
    fit_rows = pairs[pairs.participant.isin(fit_parts) & (pairs.label == 0)]
    check = pairs[~pairs.participant.isin(fit_parts)]
    thr = fit_thresholds(list(fit_rows.change), a.quantile)
    flags = ChangeFlags(thr)

    def rate(rows, k=None):
        if not len(rows):
            return None
        fired = [[f for f in flags.thresholds if c[f] > flags.thresholds[f]] for c in rows.change]
        return float(np.mean([(k in f) if k else bool(f) for f in fired]))

    ben, mal = check[check.label == 0], check[check.label == 1]
    res = dict(source=str(a.real or a.simulated), quantile=a.quantile, fitted_on_benign=int(len(fit_rows)),
               check_benign=int(len(ben)), check_malignant=int(len(mal)), thresholds=thr,
               any_flag=dict(benign=rate(ben), malignant=rate(mal)),
               per_flag={k: dict(benign=rate(ben, k), malignant=rate(mal, k)) for k in FLAGS if k in thr})
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(thresholds=thr, quantile=a.quantile, source=res["source"],
                fitted=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                note="Thresholds = quantile of the change in benign follow-ups. Simulated sources describe the simulator only.")
    (a.out / "change_flags.json").write_text(json.dumps(meta, indent=1))
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
