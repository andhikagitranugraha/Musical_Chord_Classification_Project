"""
traditional_model.py
=====================
Training pipeline for traditional machine learning models (Support Vector
Machine and Random Forest) on the extracted tabular audio features, using
GridSearchCV for hyperparameter search.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils import RANDOM_SEED, MODELS_DIR, ensure_dirs


def load_feature_dataset(
    csv_path: str, feature_prefix_filter: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the extracted features CSV and split into X (features) and y (labels).

    Args:
        csv_path: Path to ``features.csv`` produced by feature extraction.
        feature_prefix_filter: If provided, only keep feature columns whose
            name starts with one of these prefixes (e.g. ``["mfcc"]`` or
            ``["chroma"]``). If ``None``, all feature columns are used.

    Returns:
        Tuple of ``(X, y, feature_names)``.
    """
    df = pd.read_csv(csv_path)
    non_feature_cols = {"filepath", "label", "label_idx"}
    feature_cols = [c for c in df.columns if c not in non_feature_cols]

    if feature_prefix_filter is not None:
        feature_cols = [
            c for c in feature_cols if any(c.startswith(p) for p in feature_prefix_filter)
        ]

    X = df[feature_cols].values
    y = df["label_idx"].values
    return X, y, feature_cols


def split_and_scale(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Stratified train/test split followed by feature standardization.

    Args:
        X: Feature matrix.
        y: Integer label vector.
        test_size: Fraction of data reserved for testing.
        seed: Random seed for reproducibility.

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test, fitted_scaler)``.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_svm(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_SEED
) -> GridSearchCV:
    """Train an SVM classifier with GridSearchCV hyperparameter search.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        seed: Random seed for reproducibility.

    Returns:
        The fitted ``GridSearchCV`` object (``.best_estimator_`` holds the model).
    """
    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.001],
        "kernel": ["rbf"],
    }
    base_model = SVC(probability=True, random_state=seed)
    grid = GridSearchCV(base_model, param_grid, cv=3, scoring="f1_macro", n_jobs=1, verbose=0)
    grid.fit(X_train, y_train)
    return grid


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_SEED
) -> GridSearchCV:
    """Train a Random Forest classifier with GridSearchCV hyperparameter search.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        seed: Random seed for reproducibility.

    Returns:
        The fitted ``GridSearchCV`` object (``.best_estimator_`` holds the model).
    """
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 15, 30],
        "min_samples_split": [2, 5],
    }
    base_model = RandomForestClassifier(random_state=seed, n_jobs=1)
    grid = GridSearchCV(base_model, param_grid, cv=3, scoring="f1_macro", n_jobs=1, verbose=0)
    grid.fit(X_train, y_train)
    return grid


def save_model(model: Any, filename: str) -> Path:
    """Persist a trained model (or scaler) to :data:`MODELS_DIR` via joblib.

    Args:
        model: Fitted estimator or transformer.
        filename: Output filename, e.g. ``"svm_best.joblib"``.

    Returns:
        Path to the saved file.
    """
    ensure_dirs(MODELS_DIR)
    out_path = MODELS_DIR / filename
    joblib.dump(model, out_path)
    return out_path
