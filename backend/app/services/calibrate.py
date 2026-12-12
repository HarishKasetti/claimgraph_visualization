import math
from pathlib import Path

import joblib


def confidence(score, path, *, expected_context=None):
    """Only report calibration when a fitted artifact matches the active pipeline."""
    fallback = 1 / (1 + math.exp(-max(-50, min(50, score))))
    if expected_context is None or not Path(path).is_file():
        return fallback, False
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        return fallback, False
    if (artifact.get("split") != "calibration"
            or artifact.get("target") != "verdict_correctness"
            or artifact.get("context") != expected_context):
        return fallback, False
    model = artifact.get("model")
    if model is None or not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        return fallback, False
    classes = list(model.classes_)
    if True not in classes or False not in classes:
        return fallback, False
    return float(model.predict_proba([[score]])[0][classes.index(True)]), True
