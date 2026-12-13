"""Loads the trained models once and makes predictions (no web code here)."""
import json
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_NAMES = ["logistic_regression", "random_forest", "gradient_boosting"]


class ModelService:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.metrics = json.loads((models_dir / "metrics.json").read_text())
        self.best_model = self.metrics["best_model"]
        self.models = {
            name: joblib.load(models_dir / f"{name}.joblib") for name in MODEL_NAMES
        }

    def predict(self, features: dict, model_name: str | None = None) -> dict:
        name = model_name or self.best_model
        if name not in self.models:
            raise KeyError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
        pipe = self.models[name]
        X = pd.DataFrame([features])
        proba = pipe.predict_proba(X)[0]
        classes = pipe.classes_
        ranked = sorted(zip(classes, proba), key=lambda t: -t[1])
        return {
            "model": name,
            "destination_type": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in ranked},
        }
