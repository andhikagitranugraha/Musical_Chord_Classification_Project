# 🎸 Musical Chord Classification Project

Sistem klasifikasi kualitas chord musik (**Major vs Minor**) dari sinyal audio,
menggunakan pipeline lengkap: preprocessing sinyal → ekstraksi fitur audio →
Machine Learning tradisional (SVM, Random Forest) → Deep Learning (CNN pada
mel-spectrogram) → evaluasi & perbandingan menyeluruh → dashboard interaktif (Flask).

Dataset: [Musical Instrument Chord Classification (Kaggle)](https://www.kaggle.com/datasets/deepcontractor/musical-instrument-chord-classification)

> **Catatan struktur dataset nyata**: dataset ini berisi **2 kelas** (`Major`
> dan `Minor`), bukan klasifikasi per-instrumen. Total 859 klip `.wav` mono
> 44.1kHz, ±2.2 detik per klip (502 Major, 357 Minor).

---

## 📁 Struktur Proyek

```
Musical_Chord_Classification_Project/
├── dataset/                  # Data audio + hasil ekstraksi (CSV/NPY)
│   └── Audio_Files/{Major,Minor}/*.wav
├── notebooks/                # 4 notebook, urut dijalankan
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Extraction.ipynb
│   ├── 03_Traditional_ML.ipynb
│   └── 04_CNN_MelSpectrogram.ipynb
├── src/                      # Modul Python reusable (dipakai notebook, run.py, dan app/)
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── traditional_model.py
│   ├── cnn_model.py
│   ├── feature_comparison.py
│   ├── evaluation.py
│   └── utils.py
├── models/                   # Model terlatih (.joblib, .keras) + hasil metrik (.json)
├── figures/                  # Seluruh grafik & visualisasi evaluasi (18 file PNG)
├── reports/
│   └── Final_Report.pdf
├── app/                      # Dashboard Flask
│   ├── app.py                # routes (Home, Dashboard, Feature Extraction, ...)
│   ├── utils.py               # model/data loading helpers
│   ├── plotting.py            # matplotlib -> base64 image helper
│   ├── templates/             # Jinja2 HTML templates
│   └── static/                # CSS
├── requirements.txt
├── run.py
└── README.md
```

---

## ⚙️ 1. Instalasi

```bash
# (disarankan) buat virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Proyek ini menggunakan `tensorflow>=2.16` (bukan versi persis) di
`requirements.txt` justru supaya **tidak** terkunci ke satu versi Python
tertentu (mis. 3.11) — `pip` akan otomatis memasang rilis TensorFlow terbaru
yang punya wheel untuk interpreter Python yang sedang Anda pakai. Python
3.10–3.12 adalah rentang paling aman saat ini; jika Anda memakai rilis Python
yang sangat baru, TensorFlow mungkin belum punya wheel untuknya, dan Anda
akan melihat error `ERROR: No matching distribution found for tensorflow`
saat instalasi — solusinya pakai Python 3.10–3.12 di virtual environment ini
(tidak perlu mengubah Python sistem Anda).

---

## 📥 2. Download Dataset dari Kaggle

1. Buat akun di [kaggle.com](https://www.kaggle.com), lalu buka **Account → Create New API Token**
   untuk mengunduh `kaggle.json`.
2. Simpan `kaggle.json` di `~/.kaggle/kaggle.json` (Linux/Mac) atau
   `C:\Users\<username>\.kaggle\kaggle.json` (Windows), lalu:
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```
3. Download & ekstrak dataset ke folder `dataset/`:
   ```bash
   kaggle datasets download -d deepcontractor/musical-instrument-chord-classification -p dataset/
   unzip dataset/musical-instrument-chord-classification.zip -d dataset/
   ```
4. Pastikan struktur akhirnya:
   ```
   dataset/Audio_Files/Major/*.wav
   dataset/Audio_Files/Minor/*.wav
   ```

---

## 🚀 3. Menjalankan Pipeline

Setiap tahap bisa dijalankan lewat notebook (interaktif, direkomendasikan untuk
belajar/eksplorasi) **atau** lewat `run.py` (cepat, untuk reproduksi end-to-end).

### Opsi A — Notebook (berurutan)
```bash
jupyter notebook notebooks/
# jalankan berurutan: 01 -> 02 -> 03 -> 04
```

### Opsi B — CLI (`run.py`)
```bash
# EDA: bangun manifest dataset (durasi, sample rate, dsb.)
python run.py --stage eda

# Preprocessing + ekstraksi fitur -> dataset/features.csv
python run.py --stage features

# Training SVM & Random Forest (GridSearchCV) -> models/, figures/
python run.py --stage traditional

# Training CNN pada mel-spectrogram -> models/, figures/
python run.py --stage cnn

# Eksperimen perbandingan fitur: MFCC vs Chroma vs MFCC+Chroma
python run.py --stage feature_comparison

# atau jalankan semua tahap sekaligus
python run.py --stage all
```

Seluruh grafik evaluasi otomatis tersimpan ke `figures/`, model ke `models/`,
dan metrik ke `models/*.json`.

---

## 📊 4. Evaluasi

Setelah training, hasil evaluasi (accuracy, precision, recall, F1, confusion
matrix, ROC curve, classification report) tersimpan di:
- `models/traditional_results.json` — SVM & Random Forest
- `models/cnn_results.json` — CNN
- `dataset/feature_comparison_results.csv` — eksperimen MFCC/Chroma
- `figures/*.png` — seluruh visualisasi

Ringkasan hasil pada dataset ini:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM (rbf, C=100) | 77.9% | 77.2% | 77.4% | 77.3% |
| Random Forest (200 trees) | 76.2% | 77.3% | 73.2% | 73.9% |
| CNN (mel-spectrogram) | 61.0% | 62.0% | 62.2% | 61.0% |

| Eksperimen Fitur | Accuracy |
|---|---|
| MFCC only | 76.7% |
| **Chroma only** | **81.4%** |
| MFCC + Chroma | 78.5% |

Lihat `reports/Final_Report.pdf` untuk analisis lengkap.

---

## 🖥️ 5. Menjalankan Dashboard Flask

```bash
python app/app.py
# atau, dengan auto-reload saat development:
flask --app app.app run --debug
```

Buka `http://127.0.0.1:5000` di browser. Halaman yang tersedia (menu navbar):
**Home, Dataset Overview, Feature Extraction, Traditional ML, CNN Prediction,
Model Comparison, About.**

> Dashboard membaca model & hasil dari `models/`, `dataset/`, dan `figures/` —
> pastikan tahap `features`, `traditional`, `cnn`, dan `feature_comparison`
> sudah dijalankan minimal sekali sebelum membuka dashboard, agar semua
> halaman terisi data nyata.

---

## 🧩 Kualitas Kode

- Python 3.11+, mengikuti PEP8, type hints di seluruh fungsi publik.
- Setiap fungsi terdokumentasi (docstring Google-style).
- Modul dipisah per tanggung jawab: `preprocessing`, `feature_extraction`,
  `traditional_model`, `cnn_model`, `evaluation`, `utils`.
- Seed acak difiksasi (`RANDOM_SEED=42`) di seluruh pipeline untuk reprodusibilitas.

---

## 📝 Catatan Reproduksi

- `GridSearchCV` pada notebook/skrip menggunakan `cv=3` (bukan `cv=5`) sebagai
  penyesuaian untuk lingkungan pengembangan 1-core; naikkan ke `cv=5` jika
  dijalankan di mesin dengan lebih banyak CPU untuk hasil yang (berpotensi)
  sedikit lebih stabil.
- Waktu training CNN pada CPU ±3-4 menit untuk 80 epoch (dengan early stopping,
  biasanya berhenti lebih awal).
