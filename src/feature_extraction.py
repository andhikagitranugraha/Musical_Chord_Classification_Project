"""
feature_extraction.py
======================
Extracts time-domain, frequency-domain, and music-theoretic audio features
used by the traditional ML models (SVM / Random Forest), plus mel-spectrogram
generation used by the CNN pipeline.
"""

from __future__ import annotations

import numpy as np
import librosa

from src.utils import (
    SAMPLE_RATE,
    N_MFCC,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
)


def _stats(feature: np.ndarray) -> dict[str, float]:
    """Compute mean/std/max/min across the time axis of a 2D feature matrix.

    Args:
        feature: Array of shape ``(n_coeffs, n_frames)``.

    Returns:
        Dict mapping ``{stat}_{coeff_index}`` -> value, flattened across
        all coefficients and all four statistics.
    """
    out: dict[str, float] = {}
    means = feature.mean(axis=1)
    stds = feature.std(axis=1)
    maxs = feature.max(axis=1)
    mins = feature.min(axis=1)
    for i in range(feature.shape[0]):
        out[f"mean_{i}"] = float(means[i])
        out[f"std_{i}"] = float(stds[i])
        out[f"max_{i}"] = float(maxs[i])
        out[f"min_{i}"] = float(mins[i])
    return out


def extract_rms_energy(y: np.ndarray) -> dict[str, float]:
    """Root-Mean-Square energy (time domain).

    Args:
        y: Preprocessed waveform.

    Returns:
        Dict with mean/std/max/min of the RMS energy curve.
    """
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    return _prefix(_stats(rms), "rms")


def extract_zcr(y: np.ndarray) -> dict[str, float]:
    """Zero Crossing Rate (time domain).

    Args:
        y: Preprocessed waveform.

    Returns:
        Dict with mean/std/max/min of the ZCR curve.
    """
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP_LENGTH)
    return _prefix(_stats(zcr), "zcr")


def extract_spectral_centroid(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Spectral centroid (frequency domain): the "center of mass" of the spectrum.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.

    Returns:
        Dict with mean/std/max/min of the spectral centroid curve.
    """
    sc = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return _prefix(_stats(sc), "spec_centroid")


def extract_spectral_bandwidth(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Spectral bandwidth (frequency domain): spread of the spectrum around its centroid.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.

    Returns:
        Dict with mean/std/max/min of the spectral bandwidth curve.
    """
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return _prefix(_stats(sb), "spec_bandwidth")


def extract_spectral_contrast(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Spectral contrast (frequency domain): level difference between peaks and valleys
    across 7 sub-bands, useful for timbral discrimination.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.

    Returns:
        Dict with mean/std/max/min per sub-band.
    """
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return _prefix(_stats(contrast), "spec_contrast")


def extract_chroma(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Chroma features (music-theoretic): energy distribution across the 12 pitch classes.
    Highly relevant for chord/harmony discrimination.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.

    Returns:
        Dict with mean/std/max/min for each of the 12 pitch classes.
    """
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return _prefix(_stats(chroma), "chroma")


def extract_mfcc(y: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = N_MFCC) -> dict[str, float]:
    """Mel-Frequency Cepstral Coefficients (main timbral representation).

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.
        n_mfcc: Number of MFCC coefficients to compute.

    Returns:
        Dict with mean/std/max/min for each of the ``n_mfcc`` coefficients.
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return _prefix(_stats(mfcc), "mfcc")


def _prefix(stats_dict: dict[str, float], prefix: str) -> dict[str, float]:
    """Prepend a feature-family prefix to every key of a stats dict.

    Args:
        stats_dict: Output of :func:`_stats`.
        prefix: Feature family name, e.g. ``"mfcc"``.

    Returns:
        New dict with keys renamed as ``{prefix}_{stat}_{index}``.
    """
    return {f"{prefix}_{k}": v for k, v in stats_dict.items()}


def extract_all_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Extract the complete feature set for one waveform: RMS, ZCR, spectral
    centroid, spectral bandwidth, spectral contrast, chroma, and MFCC.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.

    Returns:
        A single flattened dict combining every feature family, suitable for
        one row of a pandas DataFrame.
    """
    features: dict[str, float] = {}
    features.update(extract_rms_energy(y))
    features.update(extract_zcr(y))
    features.update(extract_spectral_centroid(y, sr))
    features.update(extract_spectral_bandwidth(y, sr))
    features.update(extract_spectral_contrast(y, sr))
    features.update(extract_chroma(y, sr))
    features.update(extract_mfcc(y, sr))
    return features


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Compute a log-scaled mel-spectrogram for CNN input.

    Args:
        y: Preprocessed waveform.
        sr: Sample rate.
        n_mels: Number of mel frequency bins.
        n_fft: FFT window size.
        hop_length: Hop length between frames.

    Returns:
        2D array of shape ``(n_mels, n_frames)`` in decibel scale, min-max
        normalized to the ``[0, 1]`` range.
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_norm.astype(np.float32)
