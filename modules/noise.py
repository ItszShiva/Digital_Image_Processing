"""Estimate per-channel noise in intensity units using native image patches."""
from functools import lru_cache
from pathlib import Path
import json

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "noise_forest.json"


def features(gray):
    patch = gray.astype(np.float32)
    # Normalized second differences suppress smooth gradients.
    taps = np.array([1, -2, 1], np.float32)
    residual = cv2.sepFilter2D(patch, -1, taps, taps) / 6
    lap = cv2.Laplacian(patch, -1)
    return [float(np.percentile(np.abs(response), q))
            for response in (residual, lap, patch - cv2.GaussianBlur(patch, (5, 5), 1))
            for q in (50, 85, 95, 99)]


@lru_cache(maxsize=1)
def trees():
    return json.loads(MODEL.read_text(encoding="utf8"))


def estimate(patch):
    from modules.ranking import predict_gain
    return predict_gain(features(patch), trees())
