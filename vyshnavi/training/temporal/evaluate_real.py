"""Runs the installed production model (ml-service LongitudinalAdapter, every safety check on) on REAL serial images and
measures the gap to the simulated-follow-up results. Nothing is trained here.

  python vyshnavi/training/temporal/evaluate_real.py --manifest uq_manifest.csv --root /data/uq \
      --model ml_service/models/melanotrack-longitudinal/<version> --out training/data/real_eval

Writes
  lesions.csv   one row per lesion: label, risk, category, reasons, change-flag values
  visits.csv    all 29 measurements per visit (input of fit_change_flags.py)
  results.json  AUROC / AUPRC with participant bootstrap, false alarms among benign lesions, referral rate,
                categories by label, and (with --prefixes) the first visit at which each lesion was flagged

Metrics follow the paper evaluation (training/sequence/evaluate_paper.py) where they overlap. With few malignant
lesions (UQ: 30 melanomas in total) report them as counts; the interval says how little one number means.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "ml_service"))
sys.path.insert(0, str(REPO / "vyshnavi"))
sys.path.insert(0, str(HERE))
from real_sequences import load_manifest, sequences, summary  # noqa: E402

FLAGGED = ("shortened_interval", "specialist_referral")


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def auprc(y, s):
    order = np.argsort(-np.asarray(s, float))
    y = np.asarray(y)[order]
    if y.sum() == 0:
        return float("nan")
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def boot(y, s, groups, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    v = [fn(y[t], s[t]) for t in (np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(n))]
    return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]


DRAFT = 0  # set by --draft: decode JPEGs at about this size (fast DCT scaling); the model resizes anyway


def load_image(path: str) -> np.ndarray:
    im = Image.open(path)
    if DRAFT and im.format == "JPEG":
        im.draft("RGB", (DRAFT, DRAFT))
    return np.asarray(im.convert("RGB"))


def request(rows: pd.DataFrame):
    """Manifest rows of one lesion -> (LesionSequenceInput, images)."""
    from app.contract import LesionSequenceInput

    first = rows.visit_date.min()
    visits, images = [], {}
    for k, (d, g) in enumerate(rows.groupby("visit_date", sort=True)):
        imgs = []
        for j, r in enumerate(g.itertuples()):
            iid = f"v{k}i{j}"
            images[iid] = load_image(r.image_path)
            imgs.append({"image_id": iid, "modality": r.modality, "sha256": iid})
        visits.append({"visit_id": f"v{k}", "visit_date": str(d), "days_since_baseline": (d - first).days, "images": imgs})
    return LesionSequenceInput(lesion_ref=str(rows.lesion_id.iloc[0]), visits=visits, clinical={}), images


def full_features(model, seq, images) -> list[dict | None]:
    """All 29 measurements per visit, as the adapter computes them (same image choice and alignment; the image
    analyses come from the adapter's cache, so this costs only the measuring)."""
    from app.longitudinal.tokens import FEATURES, align, measure

    chosen = [next((i for i in v.images if i.modality == "dermoscopic"), v.images[0]) for v in seq.visits if v.images]
    main = [model._analyse(images[i.image_id]) for i in chosen]
    out = []
    for k, a in enumerate(main):
        matrix = np.array([[1, 0, 0], [0, 1, 0]], float) if k == 0 else align(main[0].frame, main[0].mask, a.frame, a.mask)[0]
        f = measure(a.frame, a.mask, matrix)
        out.append(None if f is None else dict(zip(FEATURES, map(float, f))))
    return out


_MODEL, _PREFIXES = None, False


def _init(model_dir, prefixes, draft, threads):
    global _MODEL, _PREFIXES, DRAFT
    import os
    if threads:
        os.environ["MODEL_THREADS"] = str(threads)
        import cv2
        cv2.setNumThreads(threads)
    from app.adapters.longitudinal import LongitudinalAdapter
    _MODEL, _PREFIXES, DRAFT = LongitudinalAdapter(), prefixes, draft
    _MODEL.load(Path(model_dir))


def _score(job):
    """One lesion: a result per scored prefix (or only the full sequence), and per-visit measurements."""
    lid, rows = job
    model, lesions, visit_rows = _MODEL, [], []
    dates = sorted(rows.visit_date.unique())
    for m in (range(2, len(dates) + 1) if _PREFIXES else [len(dates)]):
        try:
            seq, images = request(rows[rows.visit_date <= dates[m - 1]])
            out = model.predict(seq, images)
        except Exception as e:  # noqa: BLE001 - one bad lesion must not stop the run
            lesions.append(dict(lesion_id=lid, n_visits=m, error=repr(e)))
            continue
        p_mel = [v.melanoma_probability for v in out.visits]
        rec = dict(lesion_id=lid, participant_id=rows.participant_id.iloc[0], label=rows.label.iloc[0],
                   diagnosis=rows.get("diagnosis", pd.Series([""])).iloc[0], n_visits=m,
                   months=seq.visits[-1].days_since_baseline / 30.44, risk=out.risk_score, category=out.risk_category,
                   referral=out.referral_flag, reasons=";".join(out.reason_codes),
                   p_mel_last=p_mel[-1] if p_mel else None, change_summary=" | ".join(out.change_summary))
        lesions.append(rec)
        if m == len(dates):
            for v, vr, f in zip(seq.visits, out.visits, full_features(model, seq, images)):
                visit_rows.append(dict(lesion_id=lid, participant_id=rec["participant_id"], label=rec["label"],
                                       visit_date=v.visit_date, days=v.days_since_baseline,
                                       melanoma_probability=vr.melanoma_probability, measured=f is not None, **(f or {})))
    return lesions, visit_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--model", type=Path, required=True, help="installed model folder (segmentation.onnx, ...)")
    ap.add_argument("--out", type=Path, default=REPO / "training" / "data" / "real_eval")
    ap.add_argument("--prefixes", action="store_true", help="also score each lesion on its first 2, 3, ... visits")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=1, help="worker processes (each loads the model, one thread each)")
    ap.add_argument("--draft", type=int, default=0, help="decode JPEGs at about this size, e.g. 1500, to save time")
    a = ap.parse_args()

    df = load_manifest(a.manifest, a.root)
    df = df[df.modality.isin(["dermoscopic", "clinical_photo", "3d_tbp"])]
    print(summary(df), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(lid, rows) for n, (lid, rows) in enumerate(sequences(df)) if not a.limit or n < a.limit]
    lesions, visit_rows = [], []
    init = (str(a.model), a.prefixes, a.draft, 1 if a.procs > 1 else None)
    if a.procs > 1:
        with Pool(a.procs, initializer=_init, initargs=init) as pool:
            done = pool.imap_unordered(_score, jobs, chunksize=1)
            for n, (les_rows, vis_rows) in enumerate(done):
                lesions += les_rows
                visit_rows += vis_rows
                if n % 25 == 0:
                    print(f"{n}/{len(jobs)} lesions", flush=True)
    else:
        _init(*init)
        for n, job in enumerate(jobs):
            les_rows, vis_rows = _score(job)
            lesions += les_rows
            visit_rows += vis_rows
            if n % 25 == 0:
                print(f"{n}/{len(jobs)} lesions", flush=True)
    les = pd.DataFrame(lesions)
    les.to_csv(a.out / "lesions.csv", index=False)
    pd.DataFrame(visit_rows).to_csv(a.out / "visits.csv", index=False)

    last = les[les.n_visits == les.groupby("lesion_id").n_visits.transform("max")] if len(les) else les
    scored = last[last.risk.notna() & last.label.isin([0, 1])] if "risk" in last else last.iloc[:0]
    y, s, g = scored.label.astype(int).to_numpy(), scored.risk.to_numpy(float), scored.participant_id.astype(str).to_numpy()
    benign = last[last.label == 0]
    res = dict(manifest=str(a.manifest), model=str(a.model), lesions=int(len(last)), scored=int(len(scored)),
               malignant=int(y.sum()), errors=int(last.get("error", pd.Series(dtype=str)).notna().sum()),
               auroc=auroc(y, s), auroc_ci=boot(y, s, g, auroc) if len(scored) else None, auprc=auprc(y, s),
               benign_false_alarm=float(benign.category.isin(FLAGGED).mean()) if len(benign) else None,
               benign_referred=float(benign.referral.mean()) if len(benign) else None,
               referral_rate=float(last.referral.mean()) if len(last) else None,
               auroc_single_image_last_visit=auroc(y, scored.p_mel_last.to_numpy(float)) if len(scored) else None,
               reason_share={r: float(last.reasons.fillna("").str.contains(r).mean())
                             for r in sorted({c for x in last.reasons.dropna() for c in x.split(";") if c})},
               categories=json.loads(last.assign(category=last.category.fillna("referred"))
                                     .groupby("label").category.value_counts().unstack(fill_value=0).to_json(orient="index"))
               if len(last) else {})
    if a.prefixes and len(les):
        first = les[les.category.isin(FLAGGED) | les.referral.fillna(False)].groupby("lesion_id").n_visits.min()
        mal = last[last.label == 1].lesion_id
        res["malignant_first_flagged_or_referred_visit"] = {str(k): (int(first[k]) if k in first else None) for k in mal}
    (a.out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
