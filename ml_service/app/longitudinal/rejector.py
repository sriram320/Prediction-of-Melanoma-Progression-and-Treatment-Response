"""Refuses pictures that do not look like dermoscopy, before anything else is done with them.

Version 2 of the rejector (branch wp5-reject, training/wp5/PROTOCOL_rejector_v2.md): logistic regression on the image
classifier's embedding, the mean of 8 views. Tested once: 610 of 656 phone photos (DDI) and 4 of 500 dermoscopy images
were refused, so some photos still get through and the other checks stay on.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

FILE = "rejector.json"
# The model and its cut-off were frozen together before the test. The checksum keeps them together.
SHA256 = "d5fbd64cfeb82b7763b73625f411bcd6c481e60718920dafb50d2f777fd92a4e"
CUTOFF = 0.8463844376356625


class Rejector:
    def __init__(self, folder: Path):
        data = (Path(folder) / FILE).read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError(f"{FILE} is not the frozen rejector (wrong checksum). Run scripts/dev/download_models.ps1 -Force.")
        m = json.loads(data)
        self.mean, self.scale, self.coef = (np.array(m[k], float) for k in ("mean", "scale", "coef"))
        self.intercept = float(m["intercept"])

    def score(self, embedding: np.ndarray) -> float:
        """0 = like dermoscopy, 1 = not like dermoscopy."""
        z = (np.asarray(embedding, float) - self.mean) / self.scale
        return float(1 / (1 + np.exp(-(z @ self.coef + self.intercept))))

    def rejects(self, embedding: np.ndarray) -> bool:
        return not self.score(embedding) <= CUTOFF  # a score that is not a number is refused too
