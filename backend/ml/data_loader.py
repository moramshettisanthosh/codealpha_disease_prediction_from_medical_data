"""
Download and load UCI Heart Disease, Pima Indians Diabetes, and Breast Cancer datasets.
"""

import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer as _sklearn_breast_cancer

# Project root: codealpha_dpfmd/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"

HEART_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
PIMA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)

HEART_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

PIMA_COLUMNS = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
    "outcome",
]


def _ensure_datasets_dir() -> Path:
    if DATASETS_DIR.exists() and not DATASETS_DIR.is_dir():
        raise RuntimeError(f"{DATASETS_DIR} exists but is not a directory")
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return DATASETS_DIR


def _download_if_missing(url: str, filepath: Path) -> None:
    if not filepath.exists():
        print(f"Downloading {filepath.name}...")
        urlretrieve(url, filepath)


def load_heart_disease() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load UCI Cleveland Heart Disease dataset."""
    _ensure_datasets_dir()
    path = DATASETS_DIR / "heart_cleveland.csv"
    _download_if_missing(HEART_URL, path)

    df = pd.read_csv(path, header=None, names=HEART_COLUMNS, na_values="?")
    # Binary target: 0 = no disease, 1+ = disease -> map to 1
    df["target"] = (df["target"] > 0).astype(int)
    feature_cols = [c for c in HEART_COLUMNS if c != "target"]
    X = df[feature_cols]
    y = df["target"]
    return X, y, feature_cols


def load_diabetes() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load Pima Indians Diabetes dataset."""
    _ensure_datasets_dir()
    path = DATASETS_DIR / "pima_diabetes.csv"
    _download_if_missing(PIMA_URL, path)

    df = pd.read_csv(path, header=None, names=PIMA_COLUMNS)
    feature_cols = [c for c in PIMA_COLUMNS if c != "outcome"]
    X = df[feature_cols]
    y = df["outcome"]
    return X, y, feature_cols


def load_breast_cancer() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load Breast Cancer Wisconsin dataset via scikit-learn."""
    _ensure_datasets_dir()
    data = _sklearn_breast_cancer()
    feature_cols = list(data.feature_names)
    X = pd.DataFrame(data.data, columns=feature_cols)
    # sklearn: 0=malignant, 1=benign -> we predict disease (malignant=1)
    y = pd.Series((data.target == 0).astype(int), name="target")
    # Save a copy for reference
    df = X.copy()
    df["target"] = y
    df.to_csv(DATASETS_DIR / "breast_cancer.csv", index=False)
    return X, y, feature_cols


def get_dataset_loaders() -> dict:
    """Return mapping of disease key -> loader function."""
    return {
        "heart": load_heart_disease,
        "diabetes": load_diabetes,
        "cancer": load_breast_cancer,
    }


def get_display_names() -> dict[str, str]:
    return {
        "heart": "Heart Disease",
        "diabetes": "Diabetes",
        "cancer": "Breast Cancer",
    }
