"""Train the Wisconsin Breast Cancer tabular model and save every artifact the API needs.

Run from the project root:   python -m ml.train_tabular

Outputs (in model/):
    model.pkl            LogisticRegression
    scaler.pkl           StandardScaler
    features.json        feature names + min/max/mean (used by the UI sliders)
    metrics_tabular.json test-set metrics
"""
import json

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from backend.config import MODEL_DIR

RANDOM_STATE = 42


def main() -> dict:
    data = load_breast_cancer(as_frame=True)
    X = data.data
    # sklearn encodes 0 = malignant, 1 = benign. We flip it so that 1 = malignant,
    # which makes "positive class" mean "cancer" in every metric and probability below.
    y = 1 - data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Scaler is fitted on the training split only, so no test information leaks into training.
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(scaler.transform(X_train), y_train)

    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)
    proba = model.predict_proba(X_test_scaled)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision_malignant": precision_score(y_test, pred),
        "recall_malignant": recall_score(y_test, pred),  # sensitivity: the number that matters most
        "f1_malignant": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(y_test, pred).tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}

    stats = {
        name: {"min": float(X[name].min()), "max": float(X[name].max()), "mean": float(X[name].mean())}
        for name in X.columns
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    (MODEL_DIR / "features.json").write_text(json.dumps({"names": list(X.columns), "stats": stats}, indent=2))
    (MODEL_DIR / "metrics_tabular.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
