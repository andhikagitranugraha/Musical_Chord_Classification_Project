"""
run.py
======
Command-line orchestrator for the Musical Chord Classification pipeline.

Usage:
    python run.py --stage eda
    python run.py --stage features
    python run.py --stage traditional
    python run.py --stage cnn
    python run.py --stage feature_comparison
    python run.py --stage all
    python app/app.py          # to launch the Flask dashboard (run separately)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import (
    set_global_seed,
    list_audio_files,
    LABEL_MAP,
    RANDOM_SEED,
    MODELS_DIR,
    FIGURES_DIR,
    ensure_dirs,
)
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_all_features, extract_mel_spectrogram
from src.traditional_model import load_feature_dataset, split_and_scale, train_svm, train_random_forest, save_model
from src.cnn_model import build_cnn, get_callbacks, prepare_cnn_inputs
from src.evaluation import (
    compute_core_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    get_classification_report,
    plot_training_curves,
)
from src.feature_comparison import run_feature_comparison


def stage_eda() -> None:
    """Build the dataset manifest (filepath/label/duration/sample_rate)."""
    import soundfile as sf

    ensure_dirs(FIGURES_DIR)
    pairs = list_audio_files()
    df = pd.DataFrame(pairs, columns=["filepath", "label"])
    df["duration"] = [sf.info(fp).duration for fp in df["filepath"]]
    df["sample_rate"] = [sf.info(fp).samplerate for fp in df["filepath"]]
    df.to_csv("dataset/dataset_manifest.csv", index=False)
    print(f"[EDA] Manifest saved: {len(df)} files, classes: {df['label'].value_counts().to_dict()}")


def stage_features() -> None:
    """Run preprocessing + feature extraction on the full dataset -> features.csv."""
    pairs = list_audio_files()
    rows = []
    t0 = time.time()
    for i, (fp, label) in enumerate(pairs):
        y = preprocess_audio(fp)
        feats = extract_all_features(y)
        feats["label"] = label
        feats["label_idx"] = LABEL_MAP[label]
        feats["filepath"] = fp
        rows.append(feats)
        if (i + 1) % 100 == 0:
            print(f"[Features] {i + 1}/{len(pairs)} done ({time.time() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv("dataset/features.csv", index=False)
    print(f"[Features] Saved dataset/features.csv, shape={df.shape}, time={time.time() - t0:.1f}s")


def stage_traditional() -> None:
    """Train SVM + Random Forest with GridSearchCV and save models/metrics/figures."""
    X, y, _ = load_feature_dataset("dataset/features.csv")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    save_model(scaler, "scaler.joblib")

    results = {}
    for name, train_fn, cm_name, roc_name in [
        ("SVM", train_svm, "10_svm_confusion_matrix.png", "11_svm_roc_curve.png"),
        ("RandomForest", train_random_forest, "12_rf_confusion_matrix.png", "13_rf_roc_curve.png"),
    ]:
        t0 = time.time()
        grid = train_fn(X_train, y_train)
        train_time = time.time() - t0
        best = grid.best_estimator_

        t0 = time.time()
        y_pred = best.predict(X_test)
        infer_time = time.time() - t0
        y_score = best.predict_proba(X_test)[:, 1]

        metrics = compute_core_metrics(y_test, y_pred)
        metrics.update({"train_time_sec": train_time, "inference_time_sec": infer_time, "best_params": grid.best_params_})
        print(f"[Traditional] {name}: {metrics}")
        print(get_classification_report(y_test, y_pred))

        plot_confusion_matrix(y_test, y_pred, f"Confusion Matrix - {name}", cm_name)
        plot_roc_curve(y_test, y_score, f"ROC Curve - {name}", roc_name)
        save_model(best, f"{'svm' if name == 'SVM' else 'rf'}_best.joblib")
        results[name] = metrics

    with open(MODELS_DIR / "traditional_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("[Traditional] Done.")


def stage_cnn() -> None:
    """Build mel-spectrograms, train the CNN, save model/metrics/figures."""
    pairs = list_audio_files()
    mels, labels = [], []
    for fp, label in pairs:
        y = preprocess_audio(fp)
        mels.append(extract_mel_spectrogram(y))
        labels.append(LABEL_MAP[label])

    X = prepare_cnn_inputs(mels)
    y = np.array(labels)
    np.save("dataset/mel_X.npy", X)
    np.save("dataset/mel_y.npy", y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train)

    model = build_cnn(input_shape=X.shape[1:], num_classes=2)
    class_weight = {
        0: len(y_train) / (2 * np.sum(y_train == 0)),
        1: len(y_train) / (2 * np.sum(y_train == 1)),
    }

    t0 = time.time()
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=80, batch_size=16, callbacks=get_callbacks("cnn_best.keras"),
        class_weight=class_weight, verbose=2,
    )
    train_time = time.time() - t0

    t0 = time.time()
    y_prob = model.predict(X_test, verbose=0).flatten()
    infer_time = time.time() - t0
    y_pred = (y_prob > 0.5).astype(int)

    metrics = compute_core_metrics(y_test, y_pred)
    metrics.update({"train_time_sec": train_time, "inference_time_sec": infer_time})
    print(f"[CNN] {metrics}")
    print(get_classification_report(y_test, y_pred))

    plot_confusion_matrix(y_test, y_pred, "Confusion Matrix - CNN", "14_cnn_confusion_matrix.png")
    plot_roc_curve(y_test, y_prob, "ROC Curve - CNN", "15_cnn_roc_curve.png")
    plot_training_curves(history, "CNN", "16_cnn_training_curves.png")
    model.save(str(MODELS_DIR / "cnn_final.keras"))

    with open(MODELS_DIR / "cnn_results.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print("[CNN] Done.")


def stage_feature_comparison() -> None:
    """Run the MFCC vs Chroma vs MFCC+Chroma comparison experiment (Tahap 7)."""
    df = run_feature_comparison()
    df.to_csv("dataset/feature_comparison_results.csv", index=False)
    print(df.to_string(index=False))
    print("[FeatureComparison] Done.")


STAGES = {
    "eda": stage_eda,
    "features": stage_features,
    "traditional": stage_traditional,
    "cnn": stage_cnn,
    "feature_comparison": stage_feature_comparison,
}


def main() -> None:
    """Parse CLI args and run the requested pipeline stage(s)."""
    parser = argparse.ArgumentParser(description="Musical Chord Classification pipeline runner")
    parser.add_argument(
        "--stage",
        choices=list(STAGES.keys()) + ["all"],
        default="all",
        help="Which pipeline stage to run.",
    )
    args = parser.parse_args()

    set_global_seed()
    ensure_dirs(MODELS_DIR, FIGURES_DIR)

    if args.stage == "all":
        for name, fn in STAGES.items():
            print(f"\n{'=' * 60}\nRunning stage: {name}\n{'=' * 60}")
            fn()
    else:
        STAGES[args.stage]()


if __name__ == "__main__":
    main()
