"""Adapter registry: MODEL_ADAPTER picks one by name (see model_integration.md §5)."""
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .base import ModelAdapter
from .mock import MockAdapter



def _longitudinal() -> ModelAdapter:
    from .longitudinal import LongitudinalAdapter  # imported on use: needs OpenCV, SciPy and ONNX Runtime
    return LongitudinalAdapter()


ADAPTERS: dict[str, Callable[[], ModelAdapter]] = {"mock": MockAdapter, "longitudinal": _longitudinal}


@lru_cache(maxsize=1)
def get_adapter() -> ModelAdapter:
    name = os.environ.get("MODEL_ADAPTER", "mock")
    if name not in ADAPTERS:
        raise RuntimeError(f"Unknown MODEL_ADAPTER '{name}'. Known: {sorted(ADAPTERS)}")
    adapter = ADAPTERS[name]()
    adapter.load(Path(os.environ.get("MODEL_DIR", f"/models/{name}/0.1.0")))
    return adapter
