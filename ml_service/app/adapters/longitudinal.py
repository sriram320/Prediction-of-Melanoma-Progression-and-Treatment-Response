"""The trained MelanoTrack model (Week 6, Algorithm 1): U-Net outline, EfficientNet-B3 encoder, GRU ensemble and gate.

RESEARCH MODEL, NOT FOR CLINICAL USE: the image models are trained on public ISIC images and the sequence model on
SIMULATED follow-up visits. Anything the checks below are unsure about ends in a referral, never in a category.
"""
import base64
import hashlib
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from ..contract import ScoreEffect, ImageResult, LesionSequenceInput, PredictionOutput, VisitResult

DAYS_PER_MONTH = 30.44
CACHE_IMAGES = 48
IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], float)


def _png_b64(arr: np.ndarray) -> str:
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def _h(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0, 0, 1]])


class LongitudinalAdapter:
    name = "melanotrack-longitudinal"
    version = "0.1.0"
    is_mock = False

    def load(self, artifact_dir: Path) -> None:
        from ..longitudinal.decision import SequenceModel
        from ..longitudinal.rejector import FILE, Rejector
        from ..longitudinal.vision import Vision

        artifact_dir = Path(artifact_dir)
        # the first version (0.1.0) has no rejector; every other version must have it
        rejector = [] if artifact_dir.name == "0.1.0" else [FILE]
        missing = [f for f in ("segmentation.onnx", "classifier.onnx", "sequence.onnx", "sequence.json", *rejector)
                   if not (artifact_dir / f).exists()]
        if missing:
            raise RuntimeError(f"Model files missing in {artifact_dir}: {', '.join(missing)}")
        self.version = artifact_dir.name
        self.vision, self.sequence = Vision(artifact_dir), SequenceModel(artifact_dir)
        self.checks = self.sequence.meta["image_checks"]
        self.rejector = Rejector(artifact_dir) if rejector else None
        self._cache, self._lock = OrderedDict(), Lock()

    def health(self) -> dict:
        return {"model_name": self.name, "model_version": self.version, "is_mock": False, "device": "cpu"}

    # ------------------------------------------------------------ one image
    def _analyse(self, rgb: np.ndarray, encoded=None):
        """Cached in memory by picture content, so a new visit does not re-run the networks on the old ones (NFR-01)."""
        key = (rgb.shape, hashlib.sha256(rgb.tobytes()).hexdigest())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        a = self.vision.analyse(rgb, encoded=encoded)
        with self._lock:
            self._cache[key] = a
            while len(self._cache) > CACHE_IMAGES:
                self._cache.popitem(last=False)
        return a

    def _refused(self, pictures: list[np.ndarray]) -> tuple[list[int], list]:
        """(positions of the pictures that are not dermoscopy, encode() results to reuse). Runs the classifier only: no
        outline, no score. Pictures labelled clinical are included, because predict() outlines and aligns them too and
        scores them in a visit without dermoscopy."""
        encoded = [self.vision.encode(rgb) for rgb in pictures]
        return [k for k, e in enumerate(encoded) if self.rejector.rejects(e[1].mean(0))], encoded

    def _quality(self, a) -> tuple[float, list[str]]:
        c = self.checks
        flags = (["blur"] if a.sharpness < c["sharpness_min"] else []) + (["glare"] if a.glare > c["glare_max"] else [])
        score = 0.6 * min(a.sharpness / c["sharpness_typical"], 1) + 0.4 * max(0.0, 1 - a.glare / (2 * c["glare_max"]))
        return round(float(score), 3), flags

    def _image_reasons(self, a, modality: str) -> list[str]:
        out = []
        if self._quality(a)[1]:
            out.append("low_image_quality")
        if modality != "dermoscopic" or self.vision.ood_distance(a.embedding) > self.vision.tau_ood:
            out.append("out_of_distribution")  # the model has only ever seen dermoscopy
        if a.mask.sum() < 30:
            out.append("segmentation_low_confidence")  # no lesion found; a weak outline is judged by the backend
        return out

    # ------------------------------------------------------------ one lesion
    def predict(self, seq: LesionSequenceInput, images: dict[str, np.ndarray]) -> PredictionOutput:
        from ..longitudinal.explain import change_summary, difference_map, saliency_map
        from ..longitudinal.tokens import FEATURES, align, measure, select_visits

        visits = [v for v in seq.visits if v.images]
        ids = [i.image_id for v in visits for i in v.images]
        encoded = [None] * len(ids)
        if self.rejector is not None:
            refused, encoded = self._refused([images[i] for i in ids])
            if refused:
                return PredictionOutput(model_name=self.name, model_version=self.version, is_mock=False, referral_flag=True,
                                        reason_codes=["not_dermoscopy"], refused_image_ids=[ids[k] for k in refused])
        analyses = {i: self._analyse(images[i], e) for i, e in zip(ids, encoded)}
        chosen = [next((i for i in v.images if i.modality == "dermoscopic"), v.images[0]) for v in visits]
        main = [analyses[i.image_id] for i in chosen]
        base, base_id = main[0], chosen[0].image_id

        aligned, results, outlines = {}, [], {}
        for v in visits:
            for img in v.images:
                a = analyses[img.image_id]
                matrix, ok, q = (IDENTITY, True, 1.0) if img.image_id == base_id else align(base.frame, base.mask, a.frame, a.mask)
                aligned[img.image_id] = (matrix, ok, q)
                h, w = a.size
                found = a.mask.sum() >= 30
                mask = cv2.warpAffine(a.mask * 255, cv2.invertAffineTransform(a.to_frame), (w, h), flags=cv2.INTER_LINEAR)
                score, flags = self._quality(a)
                original = np.linalg.inv(_h(base.to_frame)) @ _h(matrix) @ _h(a.to_frame)  # original px -> baseline px
                outlines[img.image_id] = (mask > 127, original)
                results.append(ImageResult(
                    image_id=img.image_id, mask_png_b64=_png_b64(((mask > 127) * 255).astype(np.uint8)) if found else None,
                    mask_confidence=round(a.mask_confidence, 4) if found else 0.0, quality_score=score, quality_flags=flags,
                    registration_transform=original.round(6).tolist(), registration_quality=round(q, 4)))

        feats = [measure(a.frame, a.mask, aligned[i.image_id][0]) for i, a in zip(chosen, main)]
        named = [dict(zip(FEATURES, map(float, f))) if f is not None else None for f in feats]
        p_mel = [self.vision.melanoma_probability(a.logits) for a in main]
        visit_results = [VisitResult(visit_id=v.visit_id, melanoma_probability=round(p, 4), features={} if f is None else {
            **({"area_relative_to_baseline": round(f["area"] / named[0]["area"], 4)} if named[0] else {}),
            "colour_variation": round(f["colour_heterogeneity"], 3), "asymmetry": round(f["asymmetry"], 4),
            "border_irregularity": round(f["compactness"], 3)}) for v, f, p in zip(visits, named, p_mel)]
        modality = {m: any(i.modality == m for v in visits for i in v.images) for m in ("dermoscopic", "clinical_photo", "3d_tbp")}
        modality["metadata"] = False  # not used by this model (see training/sequence/train_sequence.py)

        used = select_visits(len(visits))
        reasons, where = [], {}
        for k in used:
            for r in self._image_reasons(main[k], chosen[k].modality):
                reasons.append(r)
                where.setdefault(r, []).append(chosen[k].image_id)
        out = dict(model_name=self.name, model_version=self.version, is_mock=False, images=results, visits=visit_results,
                   modality_mask=modality, reason_image_ids=where, treatment_response="pending" if seq.treatments else None)

        if len(visits) < 2:
            reasons = list(dict.fromkeys(reasons))
            out["saliency_png_b64"], out["saliency_passed_check"] = self._saliency(saliency_map, base, images[base_id])
            return PredictionOutput(**out, referral_flag=bool(reasons), reason_codes=reasons, attention_weights={visits[0].visit_id: 1.0},
                                    change_summary=[f"Baseline recorded on {visits[0].visit_date:%d %b %Y}. Later visits will be compared with it."])

        failed = [visits[k] for k in used if not aligned[chosen[k].image_id][1]]
        if failed:
            reasons.append("registration_uncertain")
            where["registration_uncertain"] = [chosen[k].image_id for k in used if not aligned[chosen[k].image_id][1]]
        unseen = [visits[k] for k in used if feats[k] is None]
        if unseen:  # no lesion outlined in a visit: measuring change would be meaningless
            reasons.append("segmentation_low_confidence")
            return PredictionOutput(**out, referral_flag=True, reason_codes=list(dict.fromkeys(reasons)), registration_warning=bool(failed),
                                    attention_weights={v.visit_id: round(1 / len(visits), 4) for v in visits}, difference_map_missing="outline",
                                    change_summary=[f"No lesion could be outlined in the visit of {v.visit_date:%d %b %Y}." for v in unseen])

        months = np.array([v.days_since_baseline for v in visits]) / DAYS_PER_MONTH
        months -= months[0]
        logit = np.array([self.vision.melanoma_probability(a.seq_logits) for a in main]).clip(1e-5, 1 - 1e-5)
        inputs = (np.stack([a.seq_embedding for a in main]), np.log(logit / (1 - logit)),
                  np.stack([f if f is not None else np.ones(len(FEATURES)) for f in feats]))
        decision, used = self.sequence.predict(*inputs, months, reasons)

        weights = {v.visit_id: 0.0 for v in visits}
        weights.update({visits[k].visit_id: round(float(a), 4) for k, a in zip(used, decision.attention)})
        focus = used[int(np.argmax(decision.attention))]
        out["saliency_png_b64"], out["saliency_passed_check"] = self._saliency(saliency_map, main[focus], images[chosen[focus].image_id])
        span = f"{visits[0].visit_date:%d %b %Y} and {visits[-1].visit_date:%d %b %Y}"
        summary = change_summary(named[0], named[-1], span)
        if failed:
            summary.append("The visits could not be aligned reliably; compare the images directly.")
        last_id = chosen[-1].image_id
        if not aligned[last_id][1]:
            out["difference_map_missing"] = "alignment"
        else:
            picture, share = difference_map(images[base_id], outlines[base_id][0], images[last_id], *outlines[last_id])
            out.update({"difference_map_missing": "skin"} if picture is None else
                       {"difference_map_png_b64": _png_b64(picture), "difference_map_share": round(share, 4)})
        codes = list(dict.fromkeys(decision.reasons))
        if not codes:  # a withheld result shows no score, so there is nothing to explain
            out["score_effects"] = self._effects([v.visit_id for v in visits], main, feats, inputs, months)
        return PredictionOutput(
            **out, risk_score=round(decision.risk, 4), risk_category=None if codes else decision.category,
            change_score=round(decision.change, 4), uncertainty_score=round(decision.uncertainty, 4), referral_flag=bool(codes),
            reason_codes=codes, attention_weights=weights, registration_warning=bool(failed), change_summary=summary)

    def _effects(self, visit_ids, main, feats, inputs, months) -> list[ScoreEffect]:
        """The same model again, with one property unchanged or one visit left out."""
        from ..longitudinal import why
        from ..longitudinal.tokens import align, measure

        def effect(kind, key, arrays, when):
            d, _ = self.sequence.predict(*arrays, when)
            return ScoreEffect(kind=kind, key=key, score_without=round(d.risk, 4), category_without=d.category_by_score)

        out = [effect("change", key, arrays, months) for key, arrays in why.v2_unchanged(*inputs)]
        for k in range(len(main)) if len(main) > 2 else ():  # one visit alone has no score
            rest = [i for i in range(len(main)) if i != k]
            f = [feats[i] for i in rest]
            if k == 0:  # another first visit: align and measure against it, as for a lesion without the old one
                base = main[1]
                f = [measure(main[i].frame, main[i].mask, IDENTITY if i == 1 else align(base.frame, base.mask, main[i].frame, main[i].mask)[0])
                     for i in rest]
            if any(x is None for x in f):
                continue
            out.append(effect("visit", visit_ids[k], (inputs[0][rest], inputs[1][rest], np.stack(f)), months[rest] - months[rest[0]]))
        return out

    def _saliency(self, saliency_map, analysis, rgb):
        picture, passed = saliency_map(self.vision, analysis, rgb)
        return _png_b64(picture), passed
