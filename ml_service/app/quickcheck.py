"""Quick check of one photo (training/quickcheck/PROTOCOL.md): one of four careful answers, never "safe", never a score.

A small model on the embedding of the unchanged image classifier. Apart from /infer and from the v2 / v3 results.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

NAME, VERSION, FILE = "melanotrack-quickcheck", "v1", "quickcheck.json"
SEE, OTHER, CANNOT, NOT_SKIN = "see_dermatologist", "other_skin_problem", "cannot_tell", "not_skin"
PHONE, DERMOSCOPY = "phone", "dermoscopy"
CANCERS = ("MEL", "BCC", "SCC")
CLASSES = ("doctor", "benign", "other")  # columns of the phone model
SHA256 = "56f61384c9c38f718e8f4785a6dbd11a387e5ff8711e7a894c78d84152493eff"  # training/quickcheck/frozen.json
# What the page may show: fixed by the rules of the protocol from the one test, never by hand. False = "cannot tell".
SHOWN = {"phone": False, "other": False, "dermoscopy": True}
MIN_SIDE = 32  # pixels; only guards against an empty picture. Everything larger goes through the tested rules


def _linear(m: dict, embedding: np.ndarray) -> np.ndarray:
    z = (np.asarray(embedding, float) - np.array(m["mean"])) / np.array(m["scale"])
    return z @ np.array(m["coef"]).T + np.array(m["intercept"])


def phone_probabilities(m: dict, embedding: np.ndarray) -> np.ndarray:
    """(needs a doctor, benign lesion, other skin problem) of one embedding or of a row per embedding."""
    s = _linear(m, embedding)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def not_skin_score(m: dict, embedding: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-_linear(m, embedding)[..., 0]))


def dermoscopy_score(logits: np.ndarray, classes: list[str], temperature: float) -> np.ndarray:
    z = np.asarray(logits, float) / temperature
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True))[..., [classes.index(c) for c in CANCERS]].sum(axis=-1)


def decide(model: dict, shown: dict, kind: str, embedding, logits, classes, temperature, rejected: bool, quality_warning: bool) -> tuple[str, str]:
    """(answer, reason) for one photo. Anything unexpected ends in "cannot tell"."""
    cut = model["cutoffs"]
    values = np.concatenate([np.ravel(embedding), np.ravel(logits)]).astype(float)
    if not np.isfinite(values).all():
        return CANNOT, "unreadable"
    if float(not_skin_score(model["not_skin"], embedding)) > cut["not_skin"]:
        return NOT_SKIN, "not_skin"
    if kind == DERMOSCOPY:
        if rejected:
            return CANNOT, "not_dermoscopy"
        if not shown["dermoscopy"]:
            return CANNOT, "not_shown"
        p = float(dermoscopy_score(logits, classes, temperature))
        return (SEE, "above") if p >= cut["dermoscopy"] else (CANNOT, "below")
    if not shown["phone"]:
        return CANNOT, "not_shown"
    p = phone_probabilities(model["phone"], embedding)
    if p[0] >= cut["doctor"]:
        return SEE, "above"
    if shown["other"] and not quality_warning and p[2] >= cut["other"]:
        return OTHER, "other"
    return CANNOT, "below"


class QuickCheck:
    def __init__(self, folder: Path, vision, rejector):
        data = (Path(folder) / FILE).read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError(f"{NAME}/{VERSION}/{FILE} is not the frozen model (wrong checksum)")
        self.model, self.vision, self.rejector = json.loads(data), vision, rejector

    def check(self, rgb: np.ndarray, kind: str, quality_warning: bool) -> tuple[str, str]:
        if min(rgb.shape[:2]) < MIN_SIDE:
            return CANNOT, "too_small"
        logits, emb, _ = self.vision.encode(rgb, 8)
        emb, logits = emb.mean(0).astype(np.float32), logits.mean(0).astype(np.float32)
        return decide(self.model, SHOWN, kind, emb, logits, self.vision.cls_meta["outputs"]["logits"]["classes"], self.vision.temperature,
                      self.rejector.rejects(emb), quality_warning)


@lru_cache(maxsize=1)
def get_model() -> QuickCheck:
    from .adapters import TRAINED_MODEL, get_adapter
    from .longitudinal.rejector import Rejector

    root = Path(os.environ.get("MODELS_ROOT") or "/models")
    images = root / TRAINED_MODEL / "v2"  # v3 uses the same image models
    if not (root / NAME / VERSION / FILE).is_file():
        raise FileNotFoundError(FILE)
    adapter = get_adapter()
    vision = getattr(adapter, "vision", None) if adapter.version in ("v2", "v3") else None
    if vision is None:
        from .longitudinal.vision import Vision
        vision = Vision(images)
    return QuickCheck(root / NAME / VERSION, vision, Rejector(images))
