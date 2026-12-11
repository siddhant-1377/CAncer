"""Service-level tests (no web server needed). Run:  pytest -q"""
import json

import pytest

from backend.config import MODEL_DIR
from backend.services.tabular import TabularService


def _service() -> TabularService:
    return TabularService(MODEL_DIR)


def _mean_row(svc: TabularService) -> dict:
    return {n: svc.feature_stats[n]["mean"] for n in svc.feature_names}


def test_average_row_returns_valid_probabilities():
    svc = _service()
    res = svc.predict(_mean_row(svc))
    assert res["prediction"] in {"Malignant", "Benign"}
    assert abs(res["probability_malignant"] + res["probability_benign"] - 1) < 1e-3
    assert len(res["top_contributors"]) == 5


def test_extreme_large_tumour_is_malignant_and_tiny_is_benign():
    svc = _service()
    big = {n: svc.feature_stats[n]["max"] for n in svc.feature_names}
    small = {n: svc.feature_stats[n]["min"] for n in svc.feature_names}
    assert svc.predict(big)["prediction"] == "Malignant"
    assert svc.predict(small)["prediction"] == "Benign"


def test_missing_unknown_and_negative_features_are_rejected():
    svc = _service()
    row = _mean_row(svc)
    with pytest.raises(ValueError):
        svc.predict({k: v for k, v in row.items() if k != "mean radius"})
    with pytest.raises(ValueError):
        svc.predict({**row, "bogus": 1.0})
    with pytest.raises(ValueError):
        svc.predict({**row, "mean radius": -1.0})
    with pytest.raises(ValueError):
        svc.predict({**row, "mean radius": float("nan")})


def test_recall_is_acceptable_for_screening():
    metrics = json.loads((MODEL_DIR / "metrics_tabular.json").read_text())
    assert metrics["recall_malignant"] >= 0.90
