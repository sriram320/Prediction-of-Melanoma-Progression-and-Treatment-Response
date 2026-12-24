"""Adapter registry (see model_integration.md §5).

MODEL_ADAPTER  `trained` (the research model; `longitudinal` is the same) or `mock`
MODEL_VERSION  version of the trained model: `v2` (default), `v3` or `v0.1.0`; the mock ignores it
MODELS_ROOT    folder that holds <model name>/<version>/ (default /models)
MODEL_DIR      optional: the exact model folder, instead of the two settings above

The trained weights are not in git. When one of MODEL_FILES is missing the service runs the mock instead, and every
answer says so (`mock_reason`). The backend then keeps nothing of the answer and refers the case to a clinician.
"""
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .base import ModelAdapter
from .mock import MockAdapter

log = logging.getLogger("ml-service")
DEFAULT_TRAINED_VERSION = "v2"
TRAINED_MODEL = "melanotrack-longitudinal"
# keep MODEL_FILES and required_files identical to those in backend/app/scripts/register_model.py (a backend test checks)
MODEL_FILES = ("segmentation.onnx", "segmentation.json", "classifier.onnx", "classifier.json", "classifier_ood.npz",
               "classifier_cam.npz", "sequence.onnx", "sequence.json", "sequence_preprocess.npz")


def required_files(folder: Path) -> tuple[str, ...]:
    """The rejector ("not a dermoscopy image") came with v2; the first version, 0.1.0, runs without it. v3 has its own
    model and uses the image models, limits and rejector in the v2 folder beside it."""
    name = Path(folder).name
    if name == "0.1.0":
        return MODEL_FILES
    if name == "v3":
        return ("frozen.json", *(f"stage1_member_{i}.json" for i in range(5)), "stage2.json",
                *(f"../v2/{f}" for f in MODEL_FILES if f not in ("sequence.onnx", "sequence_preprocess.npz")), "../v2/rejector.json")
    return (*MODEL_FILES, "rejector.json")


def _longitudinal() -> ModelAdapter:
    from .longitudinal import LongitudinalAdapter  # imported on use: needs OpenCV, SciPy and ONNX Runtime
    return LongitudinalAdapter()


def _followup() -> ModelAdapter:
    from .followup import FollowupAdapter
    return FollowupAdapter()


ADAPTERS: dict[str, Callable[[], ModelAdapter]] = {"mock": MockAdapter, "longitudinal": _longitudinal, "trained": _longitudinal}


def model_dir(name: str) -> Path:
    if explicit := os.environ.get("MODEL_DIR"):
        return Path(explicit)
    root = Path(os.environ.get("MODELS_ROOT") or "/models")
    if name == "mock":
        return root / "mock" / "0.1.0"
    version = os.environ.get("MODEL_VERSION") or DEFAULT_TRAINED_VERSION
    folder = root / TRAINED_MODEL / version
    # the first version's folder and registry entry are called 0.1.0, without the v
    return folder if folder.exists() else folder.with_name(version.removeprefix("v")) if version == "v0.1.0" else folder


@lru_cache(maxsize=1)
def get_adapter() -> ModelAdapter:
    name = os.environ.get("MODEL_ADAPTER") or "mock"
    if name not in ADAPTERS:
        raise RuntimeError(f"Unknown MODEL_ADAPTER '{name}'. Known: {sorted(ADAPTERS)}")
    folder = model_dir(name)
    missing = [f for f in required_files(folder) if not (folder / f).is_file()] if name != "mock" else []
    if missing:
        log.warning("MOCK MODEL - trained weights not found in %s (missing: %s). Every analysis is now referred to a "
                    "clinician without a result. Run scripts/dev/download_models.ps1, then restart the ml-service and the "
                    "backend.", folder, ", ".join(missing))
        return MockAdapter(mock_reason="weights_not_found")
    adapter = _followup() if name != "mock" and folder.name == "v3" else ADAPTERS[name]()
    adapter.load(folder)
    return adapter
