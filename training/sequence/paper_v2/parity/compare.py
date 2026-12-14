"""Website parity, step 3 (D:/ml-venv). Compares what the website returned with the paper evaluation. Changes nothing.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/parity/compare.py v2|v0.1.0 per_lesion_scores.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PARITY = Path(__file__).resolve().parents[3] / "data" / "paper_v2" / "parity"
OUTCOMES = ["specialist_referral", "shortened_interval", "routine_monitoring", "no_category"]
MODEL, OUTLINE = {"ambiguous_prediction", "model_disagreement"}, {"segmentation_low_confidence"}
TRUTHS = ["melanoma, changing", "melanoma, no visible change", "benign, suspicious change", "benign, no suspicious change"]


def stage(reasons):
    r = set(reasons)
    return "" if not r else "model uncertainty" if r & MODEL else "outline" if r <= OUTLINE else "photo/alignment"


def main():
    version = sys.argv[1]
    ref = json.loads((PARITY / "reference.json").read_text(encoding="utf-8"))[version]
    web = [json.loads(x) for x in (PARITY / f"website_{version}.jsonl").read_text(encoding="utf-8").splitlines()]
    w = {r["image_id"]: r for r in web}
    assert len(web) == len(w) == len(ref) == 415 and {r["image_id"] for r in ref} == set(w)
    print("model answering:", {r["model"] for r in web})
    d = pd.DataFrame([dict(image_id=r["image_id"], truth=r["truth"], paper=r["risk"], website=w[r["image_id"]]["risk"],
                           paper_cat=r["category"] or "no_category", web_cat=w[r["image_id"]]["category"] or "no_category",
                           paper_reasons=r["reasons"], web_reasons=w[r["image_id"]]["reasons"],
                           **{k: (v or {}).get("risk") for k, v in w[r["image_id"]]["why"].items()}) for r in ref])
    if len(sys.argv) > 2 and version == "v2":
        csv = pd.read_csv(sys.argv[2], float_precision="round_trip").set_index("image_id").sequence_risk
        print("reference risk vs per_lesion_scores.csv, max |difference|:", np.abs(d.set_index("image_id").paper - csv).max())
    print("\nRISK against the paper evaluation (the website rounds to 4 decimals)")
    for name in ("website", "eval", "eval_days", "eval_8views"):
        x = (d[name].astype(float) - d.paper).abs()
        print(f"  {name:12s} no score {int(x.isna().sum()):3d} | max {x.max():.6f} | median {x.median():.6f} | > 1e-4: {int((x > 1e-4).sum()):3d} | > 0.01: {int((x > .01).sum())} | > 0.1: {int((x > .1).sum())}")
    print("\nCOUNTS specialist / shortened / routine / no category        paper -> website")
    for k in [*TRUTHS, "all"]:
        g = d if k == "all" else d[d.truth == k]
        print(f"  {k:30s} {len(g):3d}  " + " / ".join(str((g.paper_cat == o).sum()) for o in OUTCOMES) + "  ->  " + " / ".join(str((g.web_cat == o).sum()) for o in OUTCOMES))
    for side in ("paper", "web"):
        print(f"  no category, {side}:", d[f"{side}_reasons"].map(stage).replace("", np.nan).value_counts().to_dict())
    both = pd.crosstab(d.paper_cat, d.web_cat).reindex(index=OUTCOMES, columns=OUTCOMES, fill_value=0)
    print("\nPAPER (rows) x WEBSITE (columns)\n" + both.to_string())
    x = d[d.paper_cat != d.web_cat]
    print(f"\nLESIONS WITH ANOTHER CATEGORY: {len(x)}")
    for r in x.itertuples():
        print(f"  {r.image_id:12s} {r.truth:30s} {r.paper_cat} -> {r.web_cat} | risk {r.paper:.4f} -> {r.website if r.website is not None else float('nan'):.4f}"
              f" | paper {','.join(r.paper_reasons) or '-'} | website {','.join(r.web_reasons) or '-'}")
    d.to_json(PARITY / f"compared_{version}.json", orient="records")


if __name__ == "__main__":
    main()
