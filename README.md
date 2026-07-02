# SMIKOLE — Water Quality Prediction using LSTM & GRU

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)

> **Perbandingan Model Long Short-Term Memory (LSTM) dan Gated Recurrent Unit (GRU) untuk Prediksi Kualitas Air Kolam Budidaya Ikan Lele Berbasis Data Time Series pada Sistem SMIKOLE.**

## 📌 Deskripsi

Proyek ini membandingkan dua arsitektur deep learning (LSTM dan GRU) untuk memprediksi parameter kualitas air kolam budidaya ikan lele **30 menit ke depan**, menggunakan data historis sensor IoT dari sistem **SMIKOLE** (Sistem Monitoring dan Kontrol Budidaya Ikan Lele).

Parameter yang diprediksi:
- **Suhu** (°C)
- **pH**
- **Dissolved Oxygen / DO** (mg/L)

## 🏗️ Arsitektur Model

```
Input (window_size, 3)
    │
    ▼
┌─────────────────────────┐
│  LSTM/GRU Layer 1       │  64 units, return_sequences=True
│  + Dropout(0.2)         │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  LSTM/GRU Layer 2       │  32 units
│  + Dropout(0.2)         │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Dense(16, ReLU)        │
│  Dense(3) → [Suhu,pH,DO]│
└─────────────────────────┘
```

## ⚙️ Konfigurasi Eksperimen

| Komponen | Nilai |
|---|---|
| Arsitektur | LSTM & GRU (Stacked 2 lapis) |
| Window Size | 30, 60, 90 timestep |
| Horizon Prediksi | 90 timestep (30 menit) |
| Optimizer | Adam (lr = 0,001) |
| Loss Function | Mean Squared Error (MSE) |
| EarlyStopping | patience = 20, restore_best_weights |
| Data Split | 70% Train · 20% Val · 10% Test |

## 🏆 Hasil — Model Terbaik

**GRU Window Size = 90** (lookback 30 menit)

| Parameter | MAE | R² | Error Relatif |
|---|---|---|---|
| Suhu (°C) | 0,1893 | 0,9133 | 4,97% |
| pH | 0,0630 | −0,1691 | 2,70% |
| DO (mg/L) | 0,1640 | 0,8762 | 3,14% |
| **Rata-rata** | **0,1388** | **0,5401** | **3,60%** |

### Peringkat Seluruh Model

| # | Model | Window Size | MAE avg | RMSE avg | R² avg |
|---|---|---|---|---|---|
| 🥇 | **GRU** | **90** | **0,1388** | **0,1767** | 0,5401 |
| 🥈 | LSTM | 90 | 0,1582 | 0,2065 | 0,5714 |
| 🥉 | GRU | 30 | 0,1756 | 0,2174 | 0,6332 |
| 4 | LSTM | 60 | 0,1808 | 0,2249 | 0,5634 |
| 5 | LSTM | 30 | 0,1912 | 0,2517 | 0,5883 |
| 6 | GRU | 60 | 0,2712 | 0,3437 | 0,3638 |

## 📁 Struktur Proyek

```
├── Train.py                          # Script utama pelatihan & evaluasi
├── README.md
└── hasil_eksperimen_ds2/
    ├── grafik/                       # Visualisasi hasil
    │   ├── training_history_*.png    # Kurva loss per epoch
    │   ├── actual_vs_pred_*.png      # Prediksi vs aktual
    │   ├── perbandingan_lstm_vs_gru.png
    │   └── pengaruh_window_size.png
    └── model/                        # Model terlatih
        ├── LSTM_WS{30,60,90}.keras
        └── GRU_WS{30,60,90}.keras
```

## 🚀 Cara Menjalankan

### Prerequisites
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib openpyxl
```

### Training
```bash
python Train.py
```

Script akan melatih 6 model (LSTM × 3 WS + GRU × 3 WS), menyimpan model terbaik, dan menghasilkan grafik perbandingan secara otomatis.

## 🛠️ Teknologi

- **Python 3.x**
- **TensorFlow / Keras** — Deep learning framework
- **Pandas & NumPy** — Data processing
- **Scikit-learn** — MinMaxScaler, metrik evaluasi
- **Matplotlib** — Visualisasi

## 📄 Lisensi

Proyek ini dikembangkan sebagai bagian dari tugas akhir (skripsi). Silakan gunakan sebagai referensi dengan menyertakan atribusi.
