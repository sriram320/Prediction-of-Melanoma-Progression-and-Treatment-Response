"""Paths and settings shared by the step 3 scripts (sequence model). Nothing here is written to git."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ML = REPO / "training" / "melanotrack_ml"
MODEL_DIR = REPO / "ml_service" / "models" / "melanotrack-longitudinal" / "0.1.0"
WORK = Path(os.environ.get("MELANO_WORK", REPO / "training" / "data" / "sequence"))  # git-ignored
IMG, MASK = WORK / "images", WORK / "masks"
SEED = 0
SIZE = 300  # working resolution: the same square images the classifier was trained on

os.environ.setdefault("MELANO_CACHE", str(WORK / "cache"))
sys.path.insert(0, str(ML / "src"))         # the team's Week 5-9 modules (simulate, register, features)
sys.path.insert(0, str(REPO / "ml_service"))  # the code that will run in production (app.longitudinal)
