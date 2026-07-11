"""
app/app.py
==========
Main entry point for the Musical Chord Classification Flask dashboard.

Run with:
    python app/app.py
    # or
    flask --app app.app run --debug

Then open http://127.0.0.1:5000 in your browser.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import librosa
import librosa.display
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request, send_file, send_from_directory, url_for

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.plotting import fig_to_base64  # noqa: E402
from app.utils import (  # noqa: E402
    extract_features_from_upload,
    figure_path,
    load_cnn_results,
    load_dataset_manifest,
    load_feature_columns,
    load_feature_comparison,
    load_models,
    load_traditional_results,
)
from src.feature_extraction import extract_mel_spectrogram  # noqa: E402
from src.preprocessing import preprocess_audio  # noqa: E402
from src.utils import CLASS_NAMES, FIGURES_DIR, SAMPLE_RATE  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALLOWED_EXTENSIONS = {"wav"}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload cap


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _save_upload_to_temp(file_storage) -> str:
    """Save a Flask ``FileStorage`` upload to a temp .wav file and return its path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        file_storage.save(f.name)
        return f.name


def _plotly_div(fig) -> str:
    """Render a Plotly figure to an embeddable <div> (JS loaded once via CDN in base.html)."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D7DCE3"),
        margin=dict(t=40, b=40, l=50, r=20),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})


# --------------------------------------------------------------------------- #
# Static figures (served from the project's figures/ directory)
# --------------------------------------------------------------------------- #
@app.route("/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(FIGURES_DIR, filename)


# --------------------------------------------------------------------------- #
# Home
# --------------------------------------------------------------------------- #
@app.route("/")
def home():
    manifest = load_dataset_manifest()
    trad = load_traditional_results()
    cnn = load_cnn_results()

    total = len(manifest) if not manifest.empty else 859
    best_model = None
    if trad:
        name, m = max(trad.items(), key=lambda kv: kv[1]["accuracy"])
        best_model = {"name": name, "accuracy": m["accuracy"] * 100}

    cnn_acc = f"{cnn.get('accuracy', 0) * 100:.1f}%" if cnn else None

    return render_template(
        "index.html",
        total=total,
        best_model=best_model,
        cnn_acc=cnn_acc,
    )


# --------------------------------------------------------------------------- #
# Dataset Overview
# --------------------------------------------------------------------------- #
@app.route("/dashboard")
def dashboard():
    manifest = load_dataset_manifest()
    class_chart = duration_chart = None

    if not manifest.empty:
        counts = manifest["label"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        fig = px.bar(
            counts, x="label", y="count", color="label", text="count",
            color_discrete_sequence=["#4C72B0", "#DD8452"],
        )
        fig.update_layout(showlegend=False, yaxis_title="Jumlah File", xaxis_title="Kelas")
        class_chart = _plotly_div(fig)

        fig2 = px.histogram(manifest, x="duration", nbins=20, color_discrete_sequence=["#55A868"])
        fig2.update_layout(xaxis_title="Durasi (detik)", yaxis_title="Frekuensi")
        duration_chart = _plotly_div(fig2)

    stats = None
    if not manifest.empty:
        stats = {
            "n_classes": manifest["label"].nunique(),
            "total": len(manifest),
            "avg_duration": f"{manifest['duration'].mean():.2f}",
            "sample_rate": int(manifest["sample_rate"].mode()[0]),
        }

    figures = {
        "waveform": figure_path("03_sample_waveform.png").exists(),
        "spectrogram": figure_path("04_sample_spectrogram.png").exists(),
        "melspectrogram": figure_path("05_sample_melspectrogram.png").exists(),
    }

    return render_template(
        "dashboard.html",
        stats=stats,
        class_chart=class_chart,
        duration_chart=duration_chart,
        figures=figures,
    )


# --------------------------------------------------------------------------- #
# Feature Extraction & Visualization
# --------------------------------------------------------------------------- #
@app.route("/feature-extraction", methods=["GET", "POST"])
def feature_extraction():
    plots = None
    error = None
    filename = None

    if request.method == "POST":
        file = request.files.get("audio_file")
        if file is None or file.filename == "":
            error = "Silakan pilih file .wav terlebih dahulu."
        elif not _allowed(file.filename):
            error = "Hanya file .wav yang didukung."
        else:
            filename = file.filename
            tmp_path = _save_upload_to_temp(file)
            try:
                y_clean = preprocess_audio(tmp_path)
                sr = SAMPLE_RATE
                plots = {}

                fig, ax = plt.subplots(figsize=(6, 3))
                librosa.display.waveshow(y_clean, sr=sr, ax=ax, color="steelblue")
                ax.set_title("Waveform (setelah preprocessing)")
                plots["waveform"] = fig_to_base64(fig)

                rms = librosa.feature.rms(y=y_clean)[0]
                fig, ax = plt.subplots(figsize=(6, 2.5))
                ax.plot(rms, color="teal")
                ax.set_title("RMS Energy")
                plots["rms"] = fig_to_base64(fig)

                mel = extract_mel_spectrogram(y_clean)
                fig, ax = plt.subplots(figsize=(6, 3))
                librosa.display.specshow(mel, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="viridis")
                ax.set_title("Mel-Spectrogram")
                plots["mel"] = fig_to_base64(fig)

                zcr = librosa.feature.zero_crossing_rate(y=y_clean)[0]
                fig, ax = plt.subplots(figsize=(6, 2.5))
                ax.plot(zcr, color="darkorange")
                ax.set_title("Zero Crossing Rate")
                plots["zcr"] = fig_to_base64(fig)

                mfcc = librosa.feature.mfcc(y=y_clean, sr=sr, n_mfcc=20)
                fig, ax = plt.subplots(figsize=(6, 3))
                librosa.display.specshow(mfcc, sr=sr, x_axis="time", ax=ax, cmap="coolwarm")
                ax.set_title("MFCC (20 koefisien)")
                plots["mfcc"] = fig_to_base64(fig)

                chroma = librosa.feature.chroma_stft(y=y_clean, sr=sr)
                fig, ax = plt.subplots(figsize=(6, 3))
                librosa.display.specshow(chroma, sr=sr, x_axis="time", y_axis="chroma", ax=ax, cmap="magma")
                ax.set_title("Chroma Features")
                plots["chroma"] = fig_to_base64(fig)

                centroid = librosa.feature.spectral_centroid(y=y_clean, sr=sr)[0]
                fig, ax = plt.subplots(figsize=(6, 2.5))
                ax.plot(centroid, color="crimson")
                ax.set_title("Spectral Centroid")
                plots["centroid"] = fig_to_base64(fig)

                contrast = librosa.feature.spectral_contrast(y=y_clean, sr=sr)
                fig, ax = plt.subplots(figsize=(6, 2.5))
                librosa.display.specshow(contrast, x_axis="time", ax=ax, cmap="cividis")
                ax.set_title("Spectral Contrast (7 sub-band)")
                plots["contrast"] = fig_to_base64(fig)
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    return render_template("feature_extraction.html", plots=plots, error=error, filename=filename)


# --------------------------------------------------------------------------- #
# Traditional ML (SVM / Random Forest)
# --------------------------------------------------------------------------- #
@app.route("/traditional-ml", methods=["GET", "POST"])
def traditional_ml():
    results = load_traditional_results()
    model_choice = request.values.get("model_choice", "SVM")
    if model_choice not in ("SVM", "Random Forest"):
        model_choice = "SVM"
    key = "SVM" if model_choice == "SVM" else "RandomForest"
    metrics = results.get(key)

    cm_figure = "10_svm_confusion_matrix.png" if key == "SVM" else "12_rf_confusion_matrix.png"
    roc_figure = "11_svm_roc_curve.png" if key == "SVM" else "13_rf_roc_curve.png"
    has_cm = figure_path(cm_figure).exists()
    has_roc = figure_path(roc_figure).exists()

    prediction = None
    error = None
    filename = None

    if request.method == "POST" and "audio_file" in request.files:
        file = request.files.get("audio_file")
        if file is None or file.filename == "":
            error = "Silakan pilih file .wav terlebih dahulu."
        elif not _allowed(file.filename):
            error = "Hanya file .wav yang didukung."
        else:
            filename = file.filename
            tmp_path = _save_upload_to_temp(file)
            try:
                models = load_models()
                if models["scaler"] is None:
                    error = "Scaler belum tersedia di models/."
                else:
                    y_clean = preprocess_audio(tmp_path)
                    feature_cols = load_feature_columns()
                    X_row = extract_features_from_upload(y_clean, feature_cols)
                    X_scaled = models["scaler"].transform(X_row.values)

                    chosen_model = models["svm"] if model_choice == "SVM" else models["rf"]
                    if chosen_model is None:
                        error = f"Model {model_choice} belum tersedia."
                    else:
                        pred = chosen_model.predict(X_scaled)[0]
                        proba = chosen_model.predict_proba(X_scaled)[0]
                        prediction = {
                            "label": CLASS_NAMES[pred],
                            "confidence": proba[pred] * 100,
                            "p_major": proba[0] * 100,
                            "p_minor": proba[1] * 100,
                        }
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    return render_template(
        "traditional_ml.html",
        model_choice=model_choice,
        metrics=metrics,
        cm_figure=cm_figure if has_cm else None,
        roc_figure=roc_figure if has_roc else None,
        prediction=prediction,
        error=error,
        filename=filename,
    )


# --------------------------------------------------------------------------- #
# CNN Prediction
# --------------------------------------------------------------------------- #
@app.route("/cnn-prediction", methods=["GET", "POST"])
def cnn_prediction():
    cnn_results = load_cnn_results()
    prediction = None
    mel_plot = None
    error = None
    filename = None

    if request.method == "POST":
        file = request.files.get("audio_file")
        if file is None or file.filename == "":
            error = "Silakan pilih file .wav terlebih dahulu."
        elif not _allowed(file.filename):
            error = "Hanya file .wav yang didukung."
        else:
            filename = file.filename
            tmp_path = _save_upload_to_temp(file)
            try:
                models = load_models()
                if models["cnn"] is None:
                    error = (
                        "Model CNN belum ditemukan di models/cnn_final.keras. "
                        "Jalankan notebooks/04_CNN_MelSpectrogram.ipynb atau "
                        "`python run.py --stage cnn` terlebih dahulu."
                    )
                else:
                    y_clean = preprocess_audio(tmp_path)
                    mel = extract_mel_spectrogram(y_clean)
                    X_input = mel[np.newaxis, ..., np.newaxis]

                    prob_minor = float(models["cnn"].predict(X_input, verbose=0).flatten()[0])
                    prob_major = 1 - prob_minor
                    pred_idx = int(prob_minor > 0.5)
                    pred_label = CLASS_NAMES[pred_idx]
                    confidence = max(prob_major, prob_minor)

                    fig, ax = plt.subplots(figsize=(6, 4))
                    librosa.display.specshow(mel, sr=SAMPLE_RATE, x_axis="time", y_axis="mel", ax=ax, cmap="viridis")
                    mel_plot = fig_to_base64(fig)

                    prediction = {
                        "label": pred_label,
                        "confidence": confidence * 100,
                        "p_major": prob_major * 100,
                        "p_minor": prob_minor * 100,
                    }
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    gradcam_exists = figure_path("18_cnn_gradcam.png").exists()

    return render_template(
        "cnn_prediction.html",
        cnn_results=cnn_results,
        prediction=prediction,
        mel_plot=mel_plot,
        error=error,
        filename=filename,
        gradcam_exists=gradcam_exists,
    )


@app.route("/cnn-prediction/download")
def cnn_prediction_download():
    """Download the last CNN prediction as CSV (values passed as query params)."""
    filename = request.args.get("filename", "audio.wav")
    label = request.args.get("label", "")
    confidence = request.args.get("confidence", "")
    p_major = request.args.get("p_major", "")
    p_minor = request.args.get("p_minor", "")

    csv_data = (
        "filename,prediction,confidence,P_Major,P_Minor\n"
        f"{filename},{label},{confidence},{p_major},{p_minor}\n"
    )
    buf = io.BytesIO(csv_data.encode("utf-8"))
    return send_file(
        buf,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"prediction_{filename}.csv",
    )


# --------------------------------------------------------------------------- #
# Model Comparison
# --------------------------------------------------------------------------- #
@app.route("/model-comparison")
def model_comparison():
    trad = load_traditional_results()
    cnn = load_cnn_results()

    table = []
    bar_chart = train_time_chart = infer_time_chart = radar_chart = None

    for name, key in [("SVM", "SVM"), ("Random Forest", "RandomForest")]:
        if key in trad:
            m = trad[key]
            table.append({
                "Model": name, "Accuracy": m["accuracy"], "Precision": m["precision"],
                "Recall": m["recall"], "F1": m["f1"],
                "Train Time (s)": m["train_time_sec"], "Inference Time (s)": m["inference_time_sec"],
            })
    if cnn:
        table.append({
            "Model": "CNN", "Accuracy": cnn["accuracy"], "Precision": cnn["precision"],
            "Recall": cnn["recall"], "F1": cnn["f1"],
            "Train Time (s)": cnn["train_time_sec"], "Inference Time (s)": cnn["inference_time_sec"],
        })

    df = pd.DataFrame(table)
    table_rows = []

    if not df.empty:
        for _, row in df.iterrows():
            table_rows.append({
                "Model": row["Model"],
                "Accuracy": f"{row['Accuracy']*100:.1f}%",
                "Precision": f"{row['Precision']*100:.1f}%",
                "Recall": f"{row['Recall']*100:.1f}%",
                "F1": f"{row['F1']*100:.1f}%",
                "Train Time (s)": f"{row['Train Time (s)']:.2f}",
                "Inference Time (s)": f"{row['Inference Time (s)']:.4f}",
            })

        df_melt = df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                           var_name="Metric", value_name="Score")
        fig = px.bar(df_melt, x="Model", y="Score", color="Metric", barmode="group",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(yaxis_tickformat=".0%")
        bar_chart = _plotly_div(fig)

        fig_t = px.bar(df, x="Model", y="Train Time (s)", color="Model",
                        color_discrete_sequence=px.colors.qualitative.Pastel)
        train_time_chart = _plotly_div(fig_t)

        fig_i = px.bar(df, x="Model", y="Inference Time (s)", color="Model",
                        color_discrete_sequence=px.colors.qualitative.Pastel)
        infer_time_chart = _plotly_div(fig_i)

        categories = ["Accuracy", "Precision", "Recall", "F1"]
        fig_radar = go.Figure()
        for _, row in df.iterrows():
            fig_radar.add_trace(go.Scatterpolar(
                r=[row[c] for c in categories] + [row[categories[0]]],
                theta=categories + [categories[0]],
                fill="toself",
                name=row["Model"],
            ))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True)
        radar_chart = _plotly_div(fig_radar)

    # Feature comparison experiment (MFCC vs Chroma vs both)
    feat_df = load_feature_comparison()
    feat_rows = []
    feat_chart = None
    best_feat = None

    if not feat_df.empty:
        for _, row in feat_df.iterrows():
            feat_rows.append({
                "experiment": row["experiment"],
                "accuracy": f"{row['accuracy']*100:.1f}%",
                "precision": f"{row['precision']*100:.1f}%",
                "recall": f"{row['recall']*100:.1f}%",
                "f1": f"{row['f1']*100:.1f}%",
                "n_features": int(row["n_features"]),
                "train_time_sec": f"{row['train_time_sec']:.3f}",
                "inference_time_sec": f"{row['inference_time_sec']:.4f}",
            })
        fig_feat = px.bar(
            feat_df.melt(id_vars="experiment", value_vars=["accuracy", "precision", "recall", "f1"],
                          var_name="Metric", value_name="Score"),
            x="experiment", y="Score", color="Metric", barmode="group",
            color_discrete_sequence=px.colors.qualitative.Set1,
        )
        fig_feat.update_layout(yaxis_tickformat=".0%", xaxis_title="Eksperimen Fitur")
        feat_chart = _plotly_div(fig_feat)

        best_row = feat_df.loc[feat_df["accuracy"].idxmax()]
        best_feat = {
            "experiment": best_row["experiment"],
            "accuracy": best_row["accuracy"] * 100,
            "n_features": int(best_row["n_features"]),
        }

    return render_template(
        "model_comparison.html",
        table_rows=table_rows,
        bar_chart=bar_chart,
        train_time_chart=train_time_chart,
        infer_time_chart=infer_time_chart,
        radar_chart=radar_chart,
        feat_rows=feat_rows,
        feat_chart=feat_chart,
        best_feat=best_feat,
    )


# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
