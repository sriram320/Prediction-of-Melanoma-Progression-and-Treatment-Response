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

from ..contract import ImageResult, LesionSequenceInput, PredictionOutput, VisitResult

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
        from ..longitudinal.change_flags import ChangeFlags
        from ..longitudinal.decision import SequenceModel
        from ..longitudinal.treatment import TreatmentModel
        from ..longitudinal.vision import Vision

        artifact_dir = Path(artifact_dir)
        missing = [f for f in ("segmentation.onnx", "classifier.onnx", "sequence.onnx", "sequence.json")
                   if not (artifact_dir / f).exists()]
        if missing:
            raise RuntimeError(f"Model files missing in {artifact_dir}: {', '.join(missing)}")
        self.version = artifact_dir.name
        self.vision, self.sequence = Vision(artifact_dir), SequenceModel(artifact_dir)
        self.checks = self.sequence.meta["image_checks"]
        # optional research add-ons; without their files the output is unchanged (no flags, response "pending")
        self.flags = ChangeFlags.load(artifact_dir / "change_flags.json")
        self.treatment = TreatmentModel.load(artifact_dir / "treatment.json")
        self._cache, self._lock = OrderedDict(), Lock()

    def health(self) -> dict:
        return {"model_name": self.name, "model_version": self.version, "is_mock": False, "device": "cpu"}

    # ------------------------------------------------------------ one image
    def _analyse(self, rgb: np.ndarray):
        """Cached in memory by picture content, so a new visit does not re-run the networks on the old ones (NFR-01)."""
        key = (rgb.shape, hashlib.sha256(rgb.tobytes()).hexdigest())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        a = self.vision.analyse(rgb)
        with self._lock:
            self._cache[key] = a
            while len(self._cache) > CACHE_IMAGES:
                self._cache.popitem(last=False)
        return a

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
        analyses = {i.image_id: self._analyse(images[i.image_id]) for v in visits for i in v.images}
        chosen = [next((i for i in v.images if i.modality == "dermoscopic"), v.images[0]) for v in visits]
        main = [analyses[i.image_id] for i in chosen]
        base, base_id = main[0], chosen[0].image_id

        aligned, results = {}, []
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
        reasons = [r for k in used for r in self._image_reasons(main[k], chosen[k].modality)]
        out = dict(model_name=self.name, model_version=self.version, is_mock=False, images=results, visits=visit_results,
                   modality_mask=modality, treatment_response=self._treatment_response(seq, visits, named))

        if len(visits) < 2:
            reasons = list(dict.fromkeys(reasons))
            out["saliency_png_b64"], out["saliency_passed_check"] = self._saliency(saliency_map, base, images[base_id])
            return PredictionOutput(**out, referral_flag=bool(reasons), reason_codes=reasons, attention_weights={visits[0].visit_id: 1.0},
                                    change_summary=[f"Baseline recorded on {visits[0].visit_date:%d %b %Y}. Later visits will be compared with it."])

        failed = [visits[k] for k in used if not aligned[chosen[k].image_id][1]]
        if failed:
            reasons.append("registration_uncertain")
        unseen = [visits[k] for k in used if feats[k] is None]
        if unseen:  # no lesion outlined in a visit: measuring change would be meaningless
            reasons.append("segmentation_low_confidence")
            return PredictionOutput(**out, referral_flag=True, reason_codes=list(dict.fromkeys(reasons)), registration_warning=bool(failed),
                                    attention_weights={v.visit_id: round(1 / len(visits), 4) for v in visits},
                                    change_summary=[f"No lesion could be outlined in the visit of {v.visit_date:%d %b %Y}." for v in unseen])

        months = np.array([v.days_since_baseline for v in visits]) / DAYS_PER_MONTH
        months -= months[0]
        logit = np.array([self.vision.melanoma_probability(a.seq_logits) for a in main]).clip(1e-5, 1 - 1e-5)
        decision, used = self.sequence.predict(
            np.stack([a.seq_embedding for a in main]), np.log(logit / (1 - logit)),
            np.stack([f if f is not None else np.ones(len(FEATURES)) for f in feats]), months, reasons)

        weights = {v.visit_id: 0.0 for v in visits}
        weights.update({visits[k].visit_id: round(float(a), 4) for k, a in zip(used, decision.attention)})
        focus = used[int(np.argmax(decision.attention))]
        out["saliency_png_b64"], out["saliency_passed_check"] = self._saliency(saliency_map, main[focus], images[chosen[focus].image_id])
        span = f"{visits[0].visit_date:%d %b %Y} and {visits[-1].visit_date:%d %b %Y}"
        summary = change_summary(named[0], named[-1], span)
        summary += self.flags.evaluate(named, [v.days_since_baseline for v in visits]).sentences
        if failed:
            summary.append("The visits could not be aligned reliably; compare the images directly.")
        out["difference_map_png_b64"] = _png_b64(difference_map(base, main[-1], aligned[chosen[-1].image_id][0]))
        codes = list(dict.fromkeys(decision.reasons))
        return PredictionOutput(
            **out, risk_score=round(decision.risk, 4), risk_category=None if codes else decision.category,
            change_score=round(decision.change, 4), uncertainty_score=round(decision.uncertainty, 4), referral_flag=bool(codes),
            reason_codes=codes, attention_weights=weights, registration_warning=bool(failed), change_summary=summary)

    def _treatment_response(self, seq: LesionSequenceInput, visits, named):
        """Latest treatment that can respond (not an excision or biopsy) against the measured visits."""
        from ..longitudinal.treatment import RESPONSE_TYPES, visits_for_treatment

        if not seq.treatments:
            return None
        if getattr(self, "treatment", None) is None:
            return "pending"
        started = [t for t in seq.treatments if t.treatment_type in RESPONSE_TYPES]
        if not started:
            return "pending"
        t = max(started, key=lambda t: t.treatment_date)
        try:
            est = self.treatment.estimate(visits_for_treatment([v.visit_date for v in visits], named, t.treatment_date),
                                          t.treatment_type)
        except Exception:  # fail-safe: never let the add-on break the risk result
            return "pending"
        return est.response

    def _saliency(self, saliency_map, analysis, rgb):
        picture, passed = saliency_map(self.vision, analysis, rgb)
        return _png_b64(picture), passed
