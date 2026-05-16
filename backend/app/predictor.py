"""
Load saved models and run inference.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

# In-memory cache: disease_key -> (bundle, metadata)
_cache: dict[str, tuple[dict, dict]] = {}


def _load_disease(disease_key: str) -> tuple[dict, dict]:
    if disease_key in _cache:
        return _cache[disease_key]

    model_path = MODELS_DIR / f"{disease_key}_model.joblib"
    meta_path = MODELS_DIR / f"{disease_key}_metadata.json"

    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Model for '{disease_key}' not found. Run: python -m backend.ml.train"
        )

    bundle = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)

    _cache[disease_key] = (bundle, metadata)
    return bundle, metadata


def predict(disease_key: str, features: dict[str, float]) -> dict:
    """
    Run prediction for given disease and patient features.
    Returns prediction label, probability, and model info.
    """
    bundle, metadata = _load_disease(disease_key)
    feature_names = metadata["feature_names"]

    # Validate all required features present
    missing = set(feature_names) - set(features.keys())
    extra = set(features.keys()) - set(feature_names)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unknown features: {sorted(extra)}")

    # Build row in correct column order
    row = pd.DataFrame([[features[f] for f in feature_names]], columns=feature_names)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    X = preprocessor.transform(row)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    # Class 1 = positive (disease present)
    disease_probability = float(proba[1])

    return {
        "disease_type": disease_key,
        "disease_name": metadata["disease_name"],
        "prediction": "Positive" if pred == 1 else "Negative",
        "probability": round(disease_probability, 4),
        "model_used": metadata["best_model"],
    }


def get_all_metadata() -> list[dict]:
    """Load metadata for all trained diseases."""
    results = []
    for key in ("heart", "diabetes", "cancer"):
        meta_path = MODELS_DIR / f"{key}_metadata.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                results.append(json.load(f))
    return results


def get_metadata(disease_key: str) -> dict:
    """Return metadata for a single disease type."""
    _, metadata = _load_disease(disease_key)
    return metadata


def list_loaded_models() -> list[str]:
    return [m["disease_key"] for m in get_all_metadata()]


def clear_cache() -> None:
    _cache.clear()
