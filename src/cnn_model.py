"""
cnn_model.py
============
CNN architecture and training pipeline operating on mel-spectrogram images,
built with TensorFlow/Keras.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from src.utils import MODELS_DIR, RANDOM_SEED, ensure_dirs


def build_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Build a compact CNN for mel-spectrogram classification.

    Architecture: 3x (Conv2D -> BatchNorm -> MaxPooling) -> Dropout -> Dense -> Softmax.
    Kept intentionally small given the dataset size (~860 clips) to reduce
    overfitting risk and keep training tractable on CPU.

    Args:
        input_shape: Shape of a single mel-spectrogram input, e.g. ``(128, 99, 1)``.
        num_classes: Number of output classes.

    Returns:
        A compiled ``tf.keras.Model``.
    """
    inputs = layers.Input(shape=input_shape)

    # Note: only 2 conv/pool blocks are used (not 3) to preserve more frequency
    # resolution. Major vs. minor chords differ mainly in the pitch position of
    # the third (a narrow frequency detail), so over-aggressive pooling was
    # found to wash out exactly the cue the model needs to discriminate on.
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Dropout(0.3)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"

    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4), loss=loss, metrics=["accuracy"])
    return model


def get_callbacks(checkpoint_name: str = "cnn_best.keras") -> list[callbacks.Callback]:
    """Build the standard callback set: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint.

    Args:
        checkpoint_name: Filename (under :data:`MODELS_DIR`) to save the best model to.

    Returns:
        List of Keras callbacks.
    """
    ensure_dirs(MODELS_DIR)
    return [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, mode="max"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6),
        callbacks.ModelCheckpoint(
            str(MODELS_DIR / checkpoint_name), monitor="val_accuracy", mode="max", save_best_only=True
        ),
    ]


def prepare_cnn_inputs(mel_specs: list[np.ndarray]) -> np.ndarray:
    """Stack a list of 2D mel-spectrograms into a 4D CNN-ready tensor.

    Args:
        mel_specs: List of ``(n_mels, n_frames)`` arrays (all same shape).

    Returns:
        Array of shape ``(n_samples, n_mels, n_frames, 1)``.
    """
    stacked = np.stack(mel_specs, axis=0)
    return stacked[..., np.newaxis]
