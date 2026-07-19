# 🐱 CatBreedAI

**Implementasi dan Analisis Perbandingan Transfer Learning MobileNetV2 dan EfficientNetB0 untuk Klasifikasi Ras Kucing Berbasis Web Menggunakan Flask.**

Capstone Project — Mata Kuliah Kecerdasan Buatan.

---

## ✨ Fitur

- Download dataset otomatis dari Kaggle via `kagglehub` (tanpa unduh manual).
- Preprocessing & augmentasi gambar (flip, rotasi, zoom, contrast).
- Training dua arsitektur transfer learning: **MobileNetV2** & **EfficientNetB0**.
- Strategi training two-phase: head training → fine-tuning.
- Evaluasi lengkap: Accuracy, Precision, Recall, F1-Score, Confusion Matrix,
  Classification Report, Training Time, dan Inference Time.
- Model terbaik otomatis dipilih & disimpan sebagai `.keras`.
- Web app Flask: upload gambar, preview, prediksi ras + confidence score.
- Dashboard perbandingan hasil kedua model dengan grafik interaktif (Chart.js).
- Desain orange & cream minimalis bertema kucing, responsif, dan siap deploy ke Railway.

## 🗂️ Struktur Proyek

```
catbreed/
├── app.py                  # Entry point Flask
├── train.py                # Pipeline training & evaluasi
├── compare.py               # Regenerasi grafik perbandingan (standalone)
├── config.py                # Konfigurasi terpusat
├── requirements.txt
├── Procfile                 # Perintah start untuk Railway (gunicorn)
├── runtime.txt               # Versi Python untuk Railway
├── routes/
│   ├── main_routes.py        # Home, Documentation, About, Contact
│   ├── predict_routes.py      # Upload & prediksi
│   └── compare_routes.py      # Dashboard perbandingan
├── utils/
│   ├── dataset_utils.py       # Download & build dataset
│   ├── model_utils.py         # Arsitektur, training, evaluasi
│   └── image_utils.py          # Preprocessing gambar upload
├── templates/                 # Halaman HTML (Jinja2 + Bootstrap 5)
├── static/{css,js,img}/        # Aset frontend
├── models/                    # Model .keras hasil training
├── dataset/                   # Dataset hasil unduhan kagglehub
└── results/                   # Hasil evaluasi (JSON) & grafik
```

## 🚀 Cara Menjalankan di Lokal

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Siapkan kredensial Kaggle

Agar `kagglehub` bisa mengunduh dataset, siapkan salah satu:

- File `kaggle.json` di `~/.kaggle/kaggle.json`, **atau**
- Environment variable `KAGGLE_USERNAME` dan `KAGGLE_KEY`

### 3. Latih model

```bash
python train.py
```

Script ini akan:
1. Mengunduh dataset `shawngano/gano-cat-breed-image-collection`.
2. Membangun dataset train/val/test + augmentasi.
3. Melatih MobileNetV2 dan EfficientNetB0 (two-phase).
4. Mengevaluasi kedua model dan menyimpan hasil ke `results/comparison_results.json`.
5. Menyimpan model terbaik ke `models/best_model.keras`.

### 4. (Opsional) Regenerasi grafik evaluasi

```bash
python compare.py
```

### 5. Jalankan aplikasi web

```bash
python app.py
```

Buka `http://localhost:5000` di browser.

## ☁️ Deploy ke Railway

1. Push project ini (termasuk folder `models/` yang sudah berisi `best_model.keras`
   hasil training lokal) ke repository GitHub.
2. Buat project baru di [Railway](https://railway.app) dan hubungkan ke repo tersebut.
3. Railway otomatis mendeteksi `runtime.txt` dan `Procfile`:
   ```
   web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
   ```
4. Set environment variable `SECRET_KEY` pada dashboard Railway.
5. Deploy — aplikasi siap diakses melalui domain yang diberikan Railway.

> **Catatan:** Training model (`train.py`) sebaiknya dijalankan di lokal atau notebook
> dengan resource yang cukup, karena proses training tidak dirancang untuk berjalan
> otomatis saat deploy. Cukup commit hasil `models/*.keras` ke repository.

## 📊 Metrik Evaluasi yang Digunakan

| Metrik | Deskripsi |
|---|---|
| Accuracy | Proporsi prediksi benar secara keseluruhan |
| Precision | Ketepatan prediksi positif per kelas (weighted) |
| Recall | Kemampuan model menemukan seluruh sampel positif (weighted) |
| F1-Score | Harmonic mean precision & recall (weighted) |
| Confusion Matrix | Distribusi prediksi benar/salah per kelas |
| Classification Report | Precision/Recall/F1 per kelas ras kucing |
| Training Time | Total waktu pelatihan (head + fine-tuning), detik |
| Inference Time | Rata-rata waktu prediksi per gambar, milidetik |

## 🎓 Dataset

[Gano Cat Breed Image Collection](https://www.kaggle.com/datasets/shawngano/gano-cat-breed-image-collection) — Kaggle.
Digunakan sepenuhnya untuk keperluan akademik/non-komersial.

## 📄 Lisensi

Proyek ini dibuat untuk keperluan tugas akademik (Capstone Project Kecerdasan Buatan).
