"""Tabular (Wisconsin features) prediction service. Loads artifacts once, predicts many times."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.config import MALIGNANT_THRESHOLD


class TabularService:
    def __init__(self, model_dir: Path):
        self.model = joblib.load(model_dir / "model.pkl")
        self.scaler = joblib.load(model_dir / "scaler.pkl")
        meta = json.loads((model_dir / "features.json").read_text())
        self.feature_names: list[str] = meta["names"]
        self.feature_stats: dict = meta["stats"]
        # Column index of the "malignant" class (label 1) inside predict_proba's output.
        self._malignant_col = list(self.model.classes_).index(1)

    def _validate(self, features: dict[str, float]) -> None:
        missing = [n for n in self.feature_names if n not in features]
        unknown = [k for k in features if k not in self.feature_names]
        if missing or unknown:
            raise ValueError(f"Feature mismatch. Missing: {missing}. Unknown: {unknown}.")
        bad = [k for k, v in features.items() if not math.isfinite(v) or v < 0]
        if bad:
            raise ValueError(f"Values must be finite and non-negative. Offending features: {bad}.")

    def predict(self, features: dict[str, float]) -> dict:
        self._validate(features)
        # DataFrame (not a bare list) keeps column order explicit and matches how the scaler was fitted.
        row = pd.DataFrame([[features[n] for n in self.feature_names]], columns=self.feature_names)
        scaled = self.scaler.transform(row)

        p_malignant = float(self.model.predict_proba(scaled)[0, self._malignant_col])
        contributions = self.model.coef_[0] * scaled[0]
        top = np.argsort(-np.abs(contributions))[:5]

        return {
            "prediction": "Malignant" if p_malignant >= MALIGNANT_THRESHOLD else "Benign",
            "probability_malignant": round(p_malignant, 4),
            "probability_benign": round(1 - p_malignant, 4),
            "threshold": MALIGNANT_THRESHOLD,
            "top_contributors": [
                {"feature": self.feature_names[i], "contribution": round(float(contributions[i]), 4)}
                for i in top
            ],
        }
