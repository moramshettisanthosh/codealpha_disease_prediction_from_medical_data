"""
Train and compare ML models; save best model and metrics per disease type.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC
from xgboost import XGBClassifier

from backend.ml.data_loader import get_dataset_loaders, get_display_names
from backend.ml.preprocessor import preprocess_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def _build_models(random_state: int = 42) -> dict:
    """Define classifiers to compare."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "svm": SVC(kernel="rbf", probability=True, random_state=random_state),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "xgboost": XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",
            random_state=random_state,
        ),
    }


def _evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute classification metrics and confusion matrix."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_disease(disease_key: str, random_state: int = 42) -> dict:
    """
    Train all models for one disease type; save best by F1 score.
    Returns summary metadata written to models/{disease_key}_metadata.json.
    """
    loaders = get_dataset_loaders()
    if disease_key not in loaders:
        raise ValueError(f"Unknown disease: {disease_key}")

    print(f"\n{'='*50}\nTraining: {get_display_names()[disease_key]}\n{'='*50}")

    X, y, feature_names = loaders[disease_key]()
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(
        X, y, random_state=random_state
    )

    models = _build_models(random_state)
    comparison = []
    best_name = None
    best_f1 = -1.0
    best_bundle = None

    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = _evaluate_model(y_test, y_pred)
        metrics["model_name"] = name
        comparison.append(metrics)

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = name
            best_bundle = {
                "model": model,
                "preprocessor": preprocessor,
                "feature_names": feature_names,
            }

        print(
            f"    {name}: acc={metrics['accuracy']}, "
            f"f1={metrics['f1_score']}"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / f"{disease_key}_model.joblib"
    joblib.dump(best_bundle, model_path)

    metadata = {
        "disease_key": disease_key,
        "disease_name": get_display_names()[disease_key],
        "feature_names": feature_names,
        "best_model": best_name,
        "best_f1_score": best_f1,
        "model_comparison": comparison,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": len(X),
        "n_features": len(feature_names),
    }

    meta_path = MODELS_DIR / f"{disease_key}_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Best model: {best_name} (F1={best_f1})")
    print(f"  Saved to {model_path}")

    return metadata


def train_all() -> dict[str, dict]:
    """Train models for heart, diabetes, and cancer."""
    results = {}
    for key in get_dataset_loaders():
        results[key] = train_disease(key)
    return results


if __name__ == "__main__":
    train_all()
