"""Puts the ml-service (app.*) and this folder (melanotrack_addons) on the import path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "ml_service", ROOT / "vyshnavi"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
