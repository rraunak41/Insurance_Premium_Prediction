"""Inference boundary for a trusted, operator-provided sklearn artifact."""
import logging
import math
import os
import pickle
from pathlib import Path

import pandas as pd

MODEL_VERSION = "1.0.0"
COLUMNS = ("bmi", "age_group", "lifestyle_risk", "city_tier", "income_lpa", "occupation")
log = logging.getLogger(__name__)


def load_model():
    path = Path(os.getenv("MODEL_PATH") or Path(__file__).with_name("model.pkl"))
    try:
        with path.open("rb") as file:
            model = pickle.load(file)
        if not all(callable(getattr(model, method, None)) for method in ("predict", "predict_proba")):
            raise ValueError("Expected a probability classifier")
        labels = list(map(str, model.classes_))
        if len(set(labels)) != len(labels) or len(labels) < 2:
            raise ValueError("Invalid model labels")
        if tuple(getattr(model, "feature_names_in_", COLUMNS)) != COLUMNS:
            raise ValueError("Unexpected feature names or order")
        return model
    except FileNotFoundError:
        log.warning("Model missing. Only feature preview is available.")
    except Exception:
        log.exception("Could not initialize classifier")
    return None


def predict_output(model, features):
    frame = pd.DataFrame([features], columns=COLUMNS)
    label = str(model.predict(frame)[0])
    scores = list(map(float, model.predict_proba(frame)[0]))
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores) or not math.isclose(
        sum(scores), 1, abs_tol=1e-6
    ):
        raise ValueError("Invalid class probabilities")
    probabilities = dict(zip(map(str, model.classes_), scores, strict=True))
    return {
        "predicted_category": label,
        "confidence": probabilities[label],
        "class_probabilities": probabilities,
    }
