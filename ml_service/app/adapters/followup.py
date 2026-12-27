"""Model v3: melanoma risk from real follow-up (training/v3/PROTOCOL.md). Runs beside v2, chosen with MODEL_VERSION=v3.

It uses v2's image models and v2's rejector, from the v2 folder next to its own. Differences from v2 that matter here:
- the risk is an estimated chance of melanoma, not simulated progression, and the cut-offs are near 0.01;
- large JPEGs are decoded at about 1,500 px, as in training; the rejector still sees the full picture, as when it was frozen;
- visits are compared through the lesion itself, and measured with one outline view; the checks use eight;
- one picture per day counts, the first dermoscopic one. The number of visits lowers the risk, so a second visit on the
  same day must not count.
"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..contract import ImageResult, LesionSequenceInput, PredictionOutput, ScoreEffect, VisitResult

DRAFT = 1500
IMAGE_MODELS = "v2"


def _png_b64(picture: np.ndarray) -> str:
    from .longitudinal import _png_b64 as encode
    return encode(picture)


def _h(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0, 0, 1]])


class FollowupAdapter:
    name = "melanotrack-longitudinal"
    version = "v3"
    is_mock = False

    def load(self, artifact_dir: Path) -> None:
        from ..longitudinal.followup import FollowupModel
        from ..longitudinal.rejector import Rejector
        from ..longitudinal.vision import Vision

        artifact_dir = Path(artifact_dir)
        self.version, images = artifact_dir.name, artifact_dir.parent / IMAGE_MODELS
        self.model, self.vision, self.rejector = FollowupModel(artifact_dir), Vision(images), Rejector(images)
        self.quality = json.loads((images / "sequence.json").read_text(encoding="utf-8"))["image_checks"]
        lim = self.limits = self.model.meta["safety_limits"]
        if (lim["sharpness_min"], lim["glare_max"]) != (self.quality["sharpness_min"], self.quality["glare_max"]) \
                or abs(lim["tau_ood"] - self.vision.tau_ood) > 1e-4:
            raise RuntimeError("The v2 image models are not the ones v3 was frozen with")

    def health(self) -> dict:
        return {"model_name": self.name, "model_version": self.version, "is_mock": False, "device": "cpu"}

    @staticmethod
    def decode(data: bytes) -> tuple[np.ndarray, np.ndarray]:
        """(full picture for the rejector, picture at v3's decoding size). The same array when no reduction applies."""
        with Image.open(io.BytesIO(data)) as im:
            full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(io.BytesIO(data)) as im:
            if im.format == "JPEG":
                im.draft("RGB", (DRAFT, DRAFT))
            if im.size == full.shape[1::-1]:
                return full, full
            return full, np.asarray(im.convert("RGB"), dtype=np.uint8)

    def _measure(self, rgb: np.ndarray, encoded) -> dict:
        """One visit: vyshnavi/real_followup/extract.py visit() plus the 8-view values of training/v3/measure.py."""
        from ..longitudinal.features import describe
        from ..longitudinal.followup import crop_lesion

        a = self.vision.analyse(rgb, views=1)
        h, w = rgb.shape[:2]
        mask = (cv2.warpAffine(a.mask * 255, cv2.invertAffineTransform(a.to_frame), (w, h), flags=cv2.INTER_LINEAR) > 127).astype(np.uint8)
        crop = crop_lesion(rgb, mask)
        a8 = self.vision.analyse(rgb, encoded=encoded)
        return dict(p_mel=self.vision.melanoma_probability(a.seq_logits), emb=a.seq_embedding.astype(np.float32), sharpness=a.sharpness,
                    glare=a.glare, ood=self.vision.ood_distance(a.embedding), found=crop is not None,
                    area_frac=crop.area_frac if crop else np.nan, feats=describe(crop.rgb, crop.mask) if crop is not None else None,
                    sharpness8=float(a8.sharpness), glare8=float(a8.glare), ood8=self.vision.ood_distance(a8.embedding),
                    mask_area8=int(a8.mask.sum()), mask_conf8=float(a8.mask_confidence), _crop=crop, _mask=mask, _a=a, _a8=a8)

    def _compare(self, rec: list[dict], pairs: dict) -> list[dict]:
        """The visits with their change since the first and since the previous visit. `pairs` keeps every alignment, so a
        pair of photos is aligned once, however often it is needed."""
        from ..longitudinal.followup import align, crop_matrix, structure_change

        out = [dict(m) for m in rec]
        for k, m in enumerate(out):
            for name, base in (("base", out[0]), ("prev", out[k - 1])):
                if k == 0 or m["_crop"] is None or base["_crop"] is None:
                    continue
                key = (base["day"], m["day"])
                if key not in pairs:
                    al = align(base["_crop"], m["_crop"])
                    pairs[key] = (structure_change(base["_crop"], m["_crop"], al),
                                  np.linalg.inv(crop_matrix(base["_mask"])) @ _h(al.matrix) @ crop_matrix(m["_mask"]))  # picture pixels
                m[f"change_{name}"] = pairs[key][0]
                if name == "base":
                    m["_to_base"] = pairs[key][1]
        return out

    def _effects(self, visit_ids: list[str], rec: list[dict], f: dict, pairs: dict) -> list[ScoreEffect]:
        """The same model again, with one input changed or one visit left out."""
        from ..longitudinal import why
        from ..longitudinal.followup import lesion_features

        def effect(kind, key, features):
            d = self.model.decide(features)
            return ScoreEffect(kind=kind, key=key, score_without=round(d.risk, 6), category_without=d.category)

        out = [effect("change", key, g) for key, g in why.v3_unchanged(f)] + [effect("typical", key, g) for key, g in why.v3_typical(f)]
        for k in range(len(rec)) if len(rec) > 2 else ():  # one visit alone has no score
            g = lesion_features({"visits": self._compare(rec[:k] + rec[k + 1:], pairs)})
            if g is not None:
                out.append(effect("visit", visit_ids[k], g))
        return out

    def _quality(self, v: dict) -> tuple[float, list[str]]:
        c = self.quality
        flags = (["blur"] if v["sharpness8"] < c["sharpness_min"] else []) + (["glare"] if v["glare8"] > c["glare_max"] else [])
        score = 0.6 * min(v["sharpness8"] / c["sharpness_typical"], 1) + 0.4 * max(0.0, 1 - v["glare8"] / (2 * c["glare_max"]))
        return round(float(score), 3), flags

    def predict(self, seq: LesionSequenceInput, images: dict[str, tuple[np.ndarray, np.ndarray]]) -> PredictionOutput:
        from ..longitudinal.explain import change_summary, difference_map, saliency_map
        from ..longitudinal.followup import image_reasons, lesion_features

        visits = [v for v in seq.visits if v.images]
        ids = [i.image_id for v in visits for i in v.images]
        encoded = {i: self.vision.encode(images[i][0]) for i in ids}
        refused = [i for i in ids if self.rejector.rejects(encoded[i][1].mean(0))]
        if refused:
            return PredictionOutput(model_name=self.name, model_version=self.version, is_mock=False, referral_flag=True,
                                    reason_codes=["not_dermoscopy"], refused_image_ids=refused)

        days: dict[int, tuple] = {}
        for v in visits:
            img = next((i for i in v.images if i.modality == "dermoscopic"), v.images[0])
            old = days.get(v.days_since_baseline)
            if old is None or (old[1].modality != "dermoscopic" and img.modality == "dermoscopic"):
                days[v.days_since_baseline] = (v, img)
        chosen = [days[d] for d in sorted(days)]
        rec, reasons, where = [], [], {}
        for v, img in chosen:
            full, rgb = images[img.image_id]
            m = self._measure(rgb, encoded[img.image_id] if rgb is full else None)
            m["day"] = v.days_since_baseline
            rec.append(m)
            own = image_reasons(m, self.limits)
            if img.modality != "dermoscopic" and "out_of_distribution" not in own:
                own.append("out_of_distribution")  # as in v2: the model has only ever seen dermoscopy
            reasons += own
            for r in own:
                where.setdefault(r, []).append(img.image_id)
        pairs: dict = {}
        rec = self._compare(rec, pairs)

        # what the page shows: the outline the measurements use, each visit's numbers, and the alignment
        found = [m for m in rec if m["found"]]
        results, visit_results = [], []
        scale = [np.diag([images[i.image_id][0].shape[1] / images[i.image_id][1].shape[1], images[i.image_id][0].shape[0] / images[i.image_id][1].shape[0], 1.0])
                 for _, i in chosen]  # decoded pixels -> pixels of the stored picture
        for k, ((v, img), m) in enumerate(zip(chosen, rec)):
            full = images[img.image_id][0]
            score, flags = self._quality(m)
            shift = np.eye(3) if k == 0 else m.get("_to_base")
            results.append(ImageResult(
                image_id=img.image_id, mask_confidence=round(m["mask_conf8"], 4) if m["found"] else 0.0, quality_score=score, quality_flags=flags,
                mask_png_b64=_png_b64(cv2.resize(m["_mask"] * 255, full.shape[1::-1], interpolation=cv2.INTER_NEAREST)) if m["found"] else None,
                registration_transform=None if shift is None else (scale[0] @ shift @ np.linalg.inv(scale[k])).round(6).tolist(),
                registration_quality=1.0 if k == 0 else round(m["change_base"]["align_ncc"], 4) if "change_base" in m else 0.0))
            visit_results.append(VisitResult(visit_id=v.visit_id, melanoma_probability=round(m["p_mel"], 4), features={} if not m["found"] else {
                "area_relative_to_baseline": round(m["area_frac"] / found[0]["area_frac"], 4), "colour_variation": round(m["feats"]["colour_heterogeneity"], 3),
                "asymmetry": round(m["feats"]["asymmetry"], 4), "border_irregularity": round(m["feats"]["compactness"], 3)}))
        modality = {m: any(i.modality == m for _, i in chosen) for m in ("dermoscopic", "clinical_photo", "3d_tbp")} | {"metadata": False}
        out = dict(model_name=self.name, model_version=self.version, is_mock=False, images=results, visits=visit_results, modality_mask=modality,
                   reason_image_ids=where, treatment_response="pending" if seq.treatments else None)
        picture, passed = saliency_map(self.vision, rec[-1]["_a8"], images[chosen[-1][1].image_id][1])
        out["saliency_png_b64"], out["saliency_passed_check"] = _png_b64(picture), passed

        if len(visits) < 2:
            reasons = list(dict.fromkeys(reasons))
            return PredictionOutput(**out, referral_flag=bool(reasons), reason_codes=reasons, change_summary=[
                f"Baseline recorded on {visits[0].visit_date:%d %b %Y}. Later visits will be compared with it."])
        if len(chosen) < 2:
            return PredictionOutput(**out, referral_flag=True, reason_codes=list(dict.fromkeys([*reasons, "out_of_distribution"])), change_summary=[
                "All visits have the same date. This model needs photos from at least two different days."])

        f = lesion_features({"visits": rec})
        aligned = f is not None and f.get("chg_align_ok") == 1
        if not aligned:
            reasons.append("registration_uncertain")
        if f is None:  # fewer than two visits with a lesion: nothing to compare
            return PredictionOutput(**out, referral_flag=True, reason_codes=list(dict.fromkeys(["segmentation_low_confidence", *reasons])),
                                    registration_warning=True, difference_map_missing="outline", change_summary=["A lesion could be outlined in fewer than two visits."])
        d = self.model.decide(f)
        codes = list(dict.fromkeys([*reasons, *d.reasons]))
        first, last = found[0], found[-1]
        if not codes:  # a withheld result shows no score, so there is nothing to explain
            out["score_effects"] = self._effects([v.visit_id for v, _ in chosen], rec, f, pairs)
        if first is not rec[0] or last is not rec[-1]:
            out["difference_map_missing"] = "outline"
        elif not aligned:
            out["difference_map_missing"] = "alignment"
        else:
            a, b = (images[chosen[k][1].image_id][1] for k in (0, -1))
            picture, share = difference_map(a, first["_mask"], b, last["_mask"], last["_to_base"])
            out.update({"difference_map_missing": "skin"} if picture is None else
                       {"difference_map_png_b64": _png_b64(picture), "difference_map_share": round(share, 4)})

        def sizes(m):  # a lesion-centred crop has no size of its own: use the share of the picture
            return {**m["feats"], "area": m["area_frac"], "max_diameter": m["feats"]["max_diameter"] * np.sqrt(m["area_frac"])}
        dates = [v.visit_date for (v, _), m in zip(chosen, rec) if m["found"]]
        summary = change_summary(sizes(first), sizes(last), f"{dates[0]:%d %b %Y} and {dates[-1]:%d %b %Y}")
        summary.append("Sizes are measured against the whole photo, so a different zoom also changes them.")
        if len(chosen) < len(visits):
            summary.append("Only one photo per day is used.")
        if not aligned:
            summary.append("The visits could not be aligned reliably; compare the images directly.")
        return PredictionOutput(**out, risk_score=round(d.risk, 6), risk_category=None if codes else d.category, uncertainty_score=round(d.disagreement, 4),
                                referral_flag=bool(codes), reason_codes=codes, registration_warning=not aligned, change_summary=summary)
