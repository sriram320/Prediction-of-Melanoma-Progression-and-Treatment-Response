"""The installed v2 (ml-service LongitudinalAdapter, every check on), one photo per visit. Uses Vyshnavi's evaluate_real.py as in training/v3/run_v2_test.py."""
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "vyshnavi" / "training" / "temporal"))
import evaluate_real as er  # noqa: E402

MODEL = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "v2"


def init():
    er._init(str(MODEL), False, 1500, 1)


def score(lesion_id: str, patient_id: str, days: list[float], paths: list[str]) -> dict:
    d = (pd.Timestamp("2000-01-01") + pd.to_timedelta([round(x) for x in days], unit="D")).date
    seq, images = er.request(pd.DataFrame(dict(lesion_id=lesion_id, image_path=paths, modality="dermoscopic", visit_date=d)))
    o = er._MODEL.predict(seq, images)
    return dict(lesion_id=lesion_id, patient_id=patient_id, risk=o.risk_score, category=o.risk_category or "", reasons=";".join(o.reason_codes),
                outcome="no category" if o.referral_flag or not o.risk_category else {"routine_monitoring": "routine", "shortened_interval": "shortened", "specialist_referral": "specialist"}[o.risk_category])
