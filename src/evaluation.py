"""
evaluation.py
=============
Shared evaluation utilities for both traditional ML models and the CNN:
metrics computation, confusion matrix plotting, ROC curve plotting, and
classification report generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

from src.utils import FIGURES_DIR, CLASS_NAMES, ensure_dirs


def compute_core_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 (macro-averaged for multi-class
    safety, though this project is binary Major/Minor).

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.

    Returns:
        Dict with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    filename: str,
    class_names: list[str] = CLASS_NAMES,
) -> Path:
    """Plot and save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        title: Plot title.
        filename: Output filename saved under :data:`FIGURES_DIR`.
        class_names: Display names for each class index.

    Returns:
        Path to the saved figure.
    """
    ensure_dirs(FIGURES_DIR)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    title: str,
    filename: str,
) -> Path:
    """Plot and save a binary ROC curve.

    Args:
        y_true: Ground-truth integer labels (0/1).
        y_score: Predicted probability of the positive class.
        title: Plot title.
        filename: Output filename saved under :data:`FIGURES_DIR`.

    Returns:
        Path to the saved figure.
    """
    ensure_dirs(FIGURES_DIR)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def get_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str] = CLASS_NAMES
) -> str:
    """Generate a text classification report (precision/recall/F1 per class).

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Display names for each class index.

    Returns:
        The formatted classification report string.
    """
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)


def plot_training_curves(history: Any, title_prefix: str, filename: str) -> Path:
    """Plot Keras training/validation accuracy and loss curves side by side.

    Args:
        history: A Keras ``History`` object (or dict with the same keys)
            returned by ``model.fit``.
        title_prefix: Prefix used in subplot titles (e.g. model name).
        filename: Output filename saved under :data:`FIGURES_DIR`.

    Returns:
        Path to the saved figure.
    """
    ensure_dirs(FIGURES_DIR)
    hist = history.history if hasattr(history, "history") else history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist["accuracy"], label="Training Accuracy")
    axes[0].plot(hist["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{title_prefix} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(hist["loss"], label="Training Loss")
    axes[1].plot(hist["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{title_prefix} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
