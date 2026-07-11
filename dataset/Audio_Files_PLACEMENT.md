# Lokasi Dataset Audio

Folder audio mentah (`Audio_Files/Major/*.wav`, `Audio_Files/Minor/*.wav`, 859 file, ±164MB)
TIDAK disertakan dalam ZIP ini agar ukuran file tetap wajar untuk diunggah/diunduh.

Silakan download dataset asli dari Kaggle dan letakkan di sini mengikuti instruksi
pada README.md bagian "2. Download Dataset dari Kaggle", sehingga struktur akhirnya:

    dataset/
    ├── Audio_Files/
    │   ├── Major/   (502 file .wav)
    │   └── Minor/   (357 file .wav)
    ├── dataset_manifest.csv        <- sudah ada (hasil EDA)
    ├── features.csv                <- sudah ada (hasil ekstraksi fitur, 859x175)
    ├── feature_comparison_results.csv  <- sudah ada
    ├── mel_X.npy / mel_y.npy       <- sudah ada (mel-spectrogram, untuk notebook CNN)

Seluruh model (`models/*.joblib`, `models/*.keras`) sudah dilatih menggunakan dataset
lengkap ini dan siap dipakai langsung (misalnya untuk menjalankan dashboard Flask)
TANPA perlu mendownload ulang audio mentah — audio mentah hanya diperlukan jika Anda
ingin menjalankan ulang tahap preprocessing/feature-extraction/CNN dari awal.
