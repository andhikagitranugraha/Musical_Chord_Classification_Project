"""
utils.py
========
Shared constants, path helpers, and small utility functions used across the
Musical Chord Classification project (preprocessing, feature extraction,
model training, and evaluation modules all import from here).

Author: Generated for Andhika's Chord Classification project.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Final

import numpy as np

# --------------------------------------------------------------------------- #
# Global project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATASET_DIR: Final[Path] = PROJECT_ROOT / "dataset" / "Audio_Files"
FIGURES_DIR: Final[Path] = PROJECT_ROOT / "figures"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"

# --------------------------------------------------------------------------- #
# Audio / signal-processing constants
# --------------------------------------------------------------------------- #
SAMPLE_RATE: Final[int] = 22050          # target sample rate after resampling
DURATION_SECONDS: Final[float] = 2.3     # fixed clip length (pad/truncate to this)
N_SAMPLES: Final[int] = int(SAMPLE_RATE * DURATION_SECONDS)

N_MFCC: Final[int] = 20
N_FFT: Final[int] = 2048
HOP_LENGTH: Final[int] = 512
N_MELS: Final[int] = 128

CLASS_NAMES: Final[list[str]] = ["Major", "Minor"]
LABEL_MAP: Final[dict[str, int]] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INV_LABEL_MAP: Final[dict[int, str]] = {idx: name for name, idx in LABEL_MAP.items()}

RANDOM_SEED: Final[int] = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across ``random``, ``numpy``, and (if available) TensorFlow.

    Args:
        seed: The seed value to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf  # local import: keep TF optional for non-DL scripts

        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dirs(*paths: Path) -> None:
    """Create every directory in ``paths`` (including parents) if it does not exist.

    Args:
        *paths: One or more ``Path`` objects pointing to directories.
    """
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def list_audio_files(dataset_dir: Path = DATASET_DIR) -> list[tuple[str, str]]:
    """Walk ``dataset_dir`` and collect ``(filepath, class_label)`` pairs.

    Args:
        dataset_dir: Root directory containing one sub-folder per class.

    Returns:
        A list of tuples ``(absolute_file_path, class_name)``.
    """
    pairs: list[tuple[str, str]] = []
    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for wav_file in sorted(class_dir.glob("*.wav")):
            pairs.append((str(wav_file), class_dir.name))
    return pairs


def save_figure(fig, filename: str, dpi: int = 150) -> Path:
    """Save a matplotlib figure into :data:`FIGURES_DIR` and close it.

    Args:
        fig: The matplotlib ``Figure`` object.
        filename: Output filename (e.g. ``"class_distribution.png"``).
        dpi: Resolution to save at.

    Returns:
        The full path the figure was written to.
    """
    import matplotlib.pyplot as plt

    ensure_dirs(FIGURES_DIR)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
