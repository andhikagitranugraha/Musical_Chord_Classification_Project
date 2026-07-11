"""
feature_comparison.py
======================
Tahap 7: Feature comparison experiment. Trains the same model (SVM, fixed
hyperparameters) on three feature sets -- MFCC only, Chroma only, and
MFCC + Chroma -- and compares accuracy, precision, recall, F1, training
time, and inference time.
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.svm import SVC

from src.evaluation import compute_core_metrics
from src.traditional_model import load_feature_dataset, split_and_scale
from src.utils import RANDOM_SEED


def run_feature_comparison(csv_path: str = "dataset/features.csv") -> pd.DataFrame:
    """Run the 3-way feature comparison experiment and return a results table.

    Args:
        csv_path: Path to the extracted features CSV.

    Returns:
        DataFrame with one row per experiment (feature set) and columns for
        accuracy, precision, recall, f1, train_time_sec, inference_time_sec.
    """
    experiments = {
        "MFCC only": ["mfcc"],
        "Chroma only": ["chroma"],
        "MFCC + Chroma": ["mfcc", "chroma"],
    }

    rows = []
    for exp_name, prefixes in experiments.items():
        X, y, feat_names = load_feature_dataset(csv_path, feature_prefix_filter=prefixes)
        X_train, X_test, y_train, y_test, _ = split_and_scale(X, y)

        # Fixed hyperparameters (same model config across all 3 experiments,
        # taken from the best SVM found in Tahap 5, kept constant for fairness).
        model = SVC(C=100, gamma="auto", kernel="rbf", probability=True, random_state=RANDOM_SEED)

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        infer_time = time.time() - t0

        metrics = compute_core_metrics(y_test, y_pred)
        metrics["experiment"] = exp_name
        metrics["n_features"] = len(feat_names)
        metrics["train_time_sec"] = train_time
        metrics["inference_time_sec"] = infer_time
        rows.append(metrics)

    df = pd.DataFrame(rows)
    cols = ["experiment", "n_features", "accuracy", "precision", "recall", "f1", "train_time_sec", "inference_time_sec"]
    return df[cols]
