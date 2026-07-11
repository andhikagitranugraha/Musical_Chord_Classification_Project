"""
preprocessing.py
=================
Audio preprocessing utilities: loading, resampling, mono conversion,
silence trimming, amplitude normalization, and fixed-length padding /
truncation. Built on top of ``librosa``.
"""

from __future__ import annotations

import numpy as np
import librosa

from src.utils import N_SAMPLES, SAMPLE_RATE


def load_audio(file_path: str, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load an audio file, resampled to ``sr`` and converted to mono.

    Args:
        file_path: Path to the ``.wav`` file.
        sr: Target sample rate.

    Returns:
        Tuple of ``(waveform, sample_rate)``.
    """
    y, orig_sr = librosa.load(file_path, sr=sr, mono=True)
    return y, sr


def trim_silence(y: np.ndarray, top_db: int = 25) -> np.ndarray:
    """Trim leading/trailing silence from a waveform.

    Args:
        y: Input waveform.
        top_db: Threshold (in dB) below reference to consider as silence.

    Returns:
        Trimmed waveform. Falls back to the original signal if trimming
        would remove the entire clip.
    """
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if y_trimmed.size == 0:
        return y
    return y_trimmed


def normalize_amplitude(y: np.ndarray) -> np.ndarray:
    """Peak-normalize a waveform to the range [-1, 1].

    Args:
        y: Input waveform.

    Returns:
        Normalized waveform. If the signal is silent (max abs == 0),
        it is returned unchanged to avoid division by zero.
    """
    peak = np.max(np.abs(y))
    if peak > 0:
        return y / peak
    return y


def pad_or_truncate(y: np.ndarray, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Force a waveform to an exact fixed length via zero-padding or truncation.

    Args:
        y: Input waveform.
        n_samples: Target number of samples.

    Returns:
        Waveform of exactly ``n_samples`` length.
    """
    if len(y) >= n_samples:
        return y[:n_samples]
    pad_width = n_samples - len(y)
    return np.pad(y, (0, pad_width), mode="constant")


def preprocess_audio(file_path: str, sr: int = SAMPLE_RATE, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Run the full preprocessing pipeline on a single audio file.

    Pipeline: load (resample + mono) -> trim silence -> normalize amplitude
    -> pad/truncate to a fixed length.

    Args:
        file_path: Path to the ``.wav`` file.
        sr: Target sample rate.
        n_samples: Target fixed length in samples.

    Returns:
        A clean, fixed-length, normalized mono waveform.
    """
    y, _ = load_audio(file_path, sr=sr)
    y = trim_silence(y)
    y = normalize_amplitude(y)
    y = pad_or_truncate(y, n_samples=n_samples)
    return y
