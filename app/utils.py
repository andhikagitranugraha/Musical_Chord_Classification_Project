"""
app/utils.py
============
Shared helper functions for the Flask chord-classification dashboard:
model/data loading (cached), feature extraction for uploaded audio, and
small helpers used across multiple routes.

This module used to be Streamlit-specific (``st.cache_resource`` /
``st.cache_data``). It now uses plain ``functools.lru_cache`` so it has no
dependency on any particular web framework.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Make the project's src/ package importable from the app/ folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import CLASS_NAMES, MODELS_DIR, FIGURES_DIR  # noqa: E402
from src.preprocessing import preprocess_audio  # noqa: E402
from src.feature_extraction import extract_all_features, extract_mel_spectrogram  # noqa: E402


@lru_cache(maxsize=1)
def load_models() -> dict:
    """Load all trained artifacts (scaler, SVM, Random Forest, CNN) once and cache them.

    Returns:
        Dict with keys ``scaler``, ``svm``, ``rf``, ``cnn`` -> loaded objects
        (``None`` for any artifact that hasn't been trained yet).
    """
    artifacts = {"scaler": None, "svm": None, "rf": None, "cnn": None}
    try:
        artifacts["scaler"] = joblib.load(MODELS_DIR / "scaler.joblib")
    except FileNotFoundError:
        pass
    try:
        artifacts["svm"] = joblib.load(MODELS_DIR / "svm_best.joblib")
    except FileNotFoundError:
        pass
    try:
        artifacts["rf"] = joblib.load(MODELS_DIR / "rf_best.joblib")
    except FileNotFoundError:
        pass
    try:
        import tensorflow as tf

        artifacts["cnn"] = tf.keras.models.load_model(MODELS_DIR / "cnn_final.keras")
    except Exception:
        pass
    return artifacts


@lru_cache(maxsize=1)
def load_feature_columns() -> list[str]:
    """Return the ordered list of feature column names used by the traditional models.

    Returns:
        List of feature column names (excludes filepath/label columns).
    """
    df = pd.read_csv(PROJECT_ROOT / "dataset" / "features.csv", nrows=1)
    return [c for c in df.columns if c not in ("filepath", "label", "label_idx")]


def load_dataset_manifest() -> pd.DataFrame:
    """Load the dataset manifest (filepath/label/duration/sample_rate) used by
    the Dashboard and Model Comparison pages.

    Returns:
        DataFrame, or an empty one if the manifest hasn't been generated yet.
    """
    path = PROJECT_ROOT / "dataset" / "dataset_manifest.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["filepath", "label", "duration", "sample_rate"])


def load_traditional_results() -> dict:
    """Load saved SVM/Random Forest metrics JSON.

    Returns:
        Dict of results, or empty dict if not available.
    """
    path = MODELS_DIR / "traditional_results.json"
    if path.exists():
        return json.loads(path.read_text())
    return {}


def load_cnn_results() -> dict:
    """Load saved CNN metrics JSON.

    Returns:
        Dict of results, or empty dict if not available.
    """
    path = MODELS_DIR / "cnn_results.json"
    if path.exists():
        return json.loads(path.read_text())
    return {}


def load_feature_comparison() -> pd.DataFrame:
    """Load Tahap-7 feature comparison results (MFCC vs Chroma vs both).

    Returns:
        DataFrame, or empty one if not available.
    """
    path = PROJECT_ROOT / "dataset" / "feature_comparison_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def extract_features_from_upload(waveform: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    """Extract the tabular feature vector for one uploaded waveform, ordered to
    match the columns the traditional models were trained on.

    Args:
        waveform: Preprocessed waveform (from :func:`src.preprocessing.preprocess_audio`).
        feature_cols: Ordered feature column names from training time.

    Returns:
        Single-row DataFrame ready to feed into ``scaler.transform``.
    """
    feats = extract_all_features(waveform)
    row = {col: feats.get(col, 0.0) for col in feature_cols}
    return pd.DataFrame([row])


def figure_path(filename: str) -> Path:
    """Resolve a filename to its full path under the project's figures/ directory.

    Args:
        filename: Figure filename, e.g. ``"01_class_distribution.png"``.

    Returns:
        Full ``Path`` to the figure (may not exist).
    """
    return FIGURES_DIR / filename
