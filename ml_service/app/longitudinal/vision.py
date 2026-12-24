"""Per-image analysis with the trained U-Net and EfficientNet-B3 (ONNX Runtime).

Every image is brought into a FRAME x FRAME working picture without distorting it (black padding on the short side,
which the registration ignores like a dermoscope's dark ring). The networks see what they were trained on instead:
the whole image resized to a square.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf

FRAME = 300
VIEWS = [(k, flip) for k in range(4) for flip in (False, True)]  # 8-way test-time augmentation
SEQ_VIEWS = 2  # the sequence model uses the embedding averaged over the first two views (image and its mirror image)


def keep_central_component(mask: np.ndarray, min_frac: float = 0.002) -> np.ndarray:
    """Largest component, preferring central ones, holes filled (as seg_classical.keep_central_component)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros(mask.shape, np.uint8)
    h, w = mask.shape
    idx = np.arange(1, n + 1)
    area = ndi.sum_labels(np.ones_like(lab), lab, idx)
    cy, cx = np.array(ndi.center_of_mass(np.ones_like(lab), lab, idx)).T
    d = np.hypot(cy - h / 2, cx - w / 2) / (0.5 * np.hypot(h, w))
    score = np.where(area >= min_frac * h * w, np.log(np.maximum(area, 1)) - 3.0 * d, -np.inf)
    if not np.isfinite(score).any():
        return np.zeros(mask.shape, np.uint8)
    return ndi.binary_fill_holes(lab == idx[int(score.argmax())]).astype(np.uint8)


@dataclass
class ImageAnalysis:
    frame: np.ndarray                  # (FRAME, FRAME, 3) uint8 RGB
    mask: np.ndarray                   # (FRAME, FRAME) uint8, 0/1
    to_frame: np.ndarray               # 2x3: original pixels -> frame pixels
    size: tuple[int, int]              # original (height, width)
    mask_confidence: float | None      # agreement of the 8 TTA outlines (None when views == 1)
    logits: np.ndarray                 # mean over the views, 9 diagnoses
    embedding: np.ndarray              # mean over all views (OOD check)
    seq_embedding: np.ndarray          # mean over SEQ_VIEWS views (sequence model input)
    seq_logits: np.ndarray
    features_map: np.ndarray | None    # last feature map of the upright view (Grad-CAM)
    view0_embedding: np.ndarray | None
    sharpness: float = 0.0
    glare: float = 0.0
    flags: list[str] = field(default_factory=list)


def to_frame(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    s = FRAME / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    oy, ox = (FRAME - nh) // 2, (FRAME - nw) // 2
    out = np.zeros((FRAME, FRAME, 3), np.uint8)
    out[oy:oy + nh, ox:ox + nw] = small
    return out, np.array([[nw / w, 0, ox], [0, nh / h, oy]], float)


def quality(frame: np.ndarray) -> tuple[float, float]:
    """(sharpness = variance of the Laplacian, glare = share of nearly white pixels), inside the picture area."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    valid = cv2.erode((frame.max(axis=2) > 35).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if valid.sum() < 500:
        return 0.0, 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=1)
    return float(lap[valid].var()), float((gray[valid] > 245).mean())


def _views(x: np.ndarray, n: int) -> np.ndarray:
    """First n dihedral views of a CHW image (same order as the training notebooks)."""
    out = []
    for k, flip in VIEWS[:n]:
        v = np.rot90(x, k, axes=(1, 2))
        out.append(v[:, :, ::-1] if flip else v)
    return np.ascontiguousarray(np.stack(out))


def _undo(p: np.ndarray, k: int, flip: bool) -> np.ndarray:
    return np.rot90(p[:, ::-1] if flip else p, -k)


class Vision:
    def __init__(self, model_dir: Path, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads if threads is not None else int(os.environ.get("MODEL_THREADS", "0"))
        model_dir = Path(model_dir)

        def session(name):
            return ort.InferenceSession(str(model_dir / name), opts, providers=["CPUExecutionProvider"])

        self.seg, self.cls = session("segmentation.onnx"), session("classifier.onnx")
        self.seg_meta = json.loads((model_dir / "segmentation.json").read_text(encoding="utf-8"))
        self.cls_meta = json.loads((model_dir / "classifier.json").read_text(encoding="utf-8"))
        self.temperature = float(self.cls_meta["temperature"])
        self.mel = int(self.cls_meta["outputs"]["logits"]["melanoma_index"])
        ood = np.load(model_dir / "classifier_ood.npz")
        self.ood_mean, self.ood_precision, self.tau_ood = ood["mean"], ood["precision"], float(ood["tau_ood"])
        cam = np.load(model_dir / "classifier_cam.npz")
        self.cam_proj, self.cam_head = cam["proj_weight"], cam["head_weight_mel"]

    @staticmethod
    def _input(rgb: np.ndarray, meta: dict) -> np.ndarray:
        size = meta["input"]["size"]
        interp = cv2.INTER_AREA if max(rgb.shape[:2]) > size else cv2.INTER_LINEAR
        x = cv2.resize(rgb, (size, size), interpolation=interp).astype(np.float32) / 255
        x = (x - np.array(meta["input"]["mean"], np.float32)) / np.array(meta["input"]["std"], np.float32)
        return x.transpose(2, 0, 1)

    def segment(self, rgb: np.ndarray, to_frame_matrix: np.ndarray, views: int = 8) -> tuple[np.ndarray, float | None]:
        """Outline in the working frame and the TTA agreement score (mean IoU of each view with the fused mask)."""
        batch = _views(self._input(rgb, self.seg_meta), views)
        logits = np.concatenate([self.seg.run(None, {"image": batch[i:i + 1]})[0] for i in range(views)])[:, 0]
        probs = np.stack([_undo(1 / (1 + np.exp(-p)), *VIEWS[i]) for i, p in enumerate(logits)])
        fused = probs.mean(0).astype(np.float32)
        h, w = rgb.shape[:2]
        side = fused.shape[0]
        # square network output -> frame: undo the squash, then the same transform as the image
        to_out = to_frame_matrix @ np.vstack([np.diag([w / side, h / side, 1.0])])
        prob = cv2.warpAffine(fused, to_out, (FRAME, FRAME), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = keep_central_component(prob > 0.5)
        if views == 1:
            return mask, None
        small = np.stack([cv2.resize(p.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR) for p in probs])
        f = small.mean(0) > 0.5
        ious = []
        for m in small > 0.5:
            union = np.logical_or(m, f).sum()
            ious.append(np.logical_and(m, f).sum() / union if union else 1.0)
        return mask, float(np.mean(ious))

    def encode(self, rgb: np.ndarray, views: int = 8):
        logits, emb, fmap = self.cls.run(None, {"image": _views(self._input(rgb, self.cls_meta), views)})
        return logits, emb, fmap[0]

    def analyse(self, rgb: np.ndarray, views: int = 8, encoded=None) -> ImageAnalysis:
        """`encoded`: the result of encode() for the same picture and views, when it was computed already."""
        frame, matrix = to_frame(rgb)
        mask, conf = self.segment(rgb, matrix, views)
        logits, emb, fmap = encoded or self.encode(rgb, max(views, SEQ_VIEWS))
        sharp, glare = quality(frame)
        return ImageAnalysis(frame=frame, mask=mask, to_frame=matrix, size=rgb.shape[:2], mask_confidence=conf,
                             logits=logits.mean(0), embedding=emb.mean(0), seq_embedding=emb[:SEQ_VIEWS].mean(0),
                             seq_logits=logits[:SEQ_VIEWS].mean(0), features_map=fmap, view0_embedding=emb[0],
                             sharpness=sharp, glare=glare)

    def melanoma_probability(self, logits: np.ndarray) -> float:
        z = logits / self.temperature
        z = np.exp(z - z.max())
        return float(z[self.mel] / z.sum())

    def ood_distance(self, embedding: np.ndarray) -> float:
        d = embedding - self.ood_mean
        return float(np.sqrt(max(d @ self.ood_precision @ d, 0.0)))

    def gradcam(self, a: ImageAnalysis) -> np.ndarray:
        """Grad-CAM of the melanoma output, 0-1, in the square the classifier saw (formula in classifier.json)."""
        e = a.view0_embedding
        gelu_grad = 0.5 * (1 + erf(e / np.sqrt(2))) + e * np.exp(-e ** 2 / 2) / np.sqrt(2 * np.pi)
        alpha = (gelu_grad * self.cam_head) @ self.cam_proj / (a.features_map.shape[1] * a.features_map.shape[2])
        cam = np.maximum(np.einsum("c,chw->hw", alpha, a.features_map), 0)
        return cam / cam.max() if cam.max() > 0 else cam
