"""
============================================================
PENELITIAN TUGAS AKHIR - SMIKOLE
Perbandingan Model LSTM dan GRU untuk Prediksi Kualitas Air
Kolam Budidaya Ikan Lele Berbasis Data Time Series
============================================================

Deskripsi:
  - Dataset : sensor IoT SMIKOLE (Temperature, pH, DO)
  - Model   : LSTM vs GRU (masing-masing 3 window size)
  - Target  : Prediksi kondisi air 30 menit ke depan (1 titik = 90 step × 20 detik)
  - Total Eksperimen: 6 (2 model × 3 window size)
============================================================
"""

# ============================================================
# IMPORT LIBRARY
# ============================================================
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend, aman untuk background
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# Pastikan stdout tidak di-buffer (penting untuk Windows)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def fprint(*args, **kwargs):
    """Print dengan flush otomatis untuk output real-time di log."""
    print(*args, **kwargs)
    sys.stdout.flush()

warnings.filterwarnings('ignore')

# ============================================================
# KONFIGURASI EKSPERIMEN
# ============================================================
# Path dataset
DATASET_PATH = r"d:\SKRIPSI\dataset_2.xlsx"
OUTPUT_DIR   = r"d:\SKRIPSI\hasil_eksperimen_ds2"

# Hyperparameter
WINDOW_SIZES    = [30, 60, 90]    # Skenario 1, 2, 3
HORIZON         = 90              # Prediksi 90 step ke depan (30 menit)
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.20
TEST_RATIO      = 0.10
EPOCHS          = 100
BATCH_SIZE      = 32
PATIENCE        = 20              # EarlyStopping patience (eksperimen 2)
LEARNING_RATE   = 0.001
RANDOM_SEED     = 42

# Nama fitur
FEATURE_NAMES   = ['Suhu (°C)', 'pH', 'DO (mg/L)']
FEATURE_COLS    = ['Suhu', 'pH', 'DO']
COLORS          = {
    'LSTM': '#3B82F6',   # Biru
    'GRU' : '#EF4444',   # Merah
}

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'grafik'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'model'), exist_ok=True)

fprint("=" * 60)
fprint("  EKSPERIMEN: LSTM vs GRU - SMIKOLE Water Quality")
fprint("=" * 60)
fprint(f"  Output directory: {OUTPUT_DIR}")
fprint(f"  Window Sizes    : {WINDOW_SIZES}")
fprint(f"  Horizon         : {HORIZON} step ({HORIZON * 20 // 60} menit)")
fprint(f"  Split           : Train {int(TRAIN_RATIO*100)}% | Val {int(VAL_RATIO*100)}% | Test {int(TEST_RATIO*100)}%")
fprint("=" * 60)


# ============================================================
# STEP 1 : LOAD DAN PREPROCESSING DATA
# ============================================================
fprint("\n[STEP 1] Loading dan Preprocessing Data...")

df = pd.read_excel(DATASET_PATH)
fprint(f"  [OK] Data dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
fprint(f"  Kolom tersedia: {df.columns.tolist()}")

# --- 1a. Konversi tipe data ---
# Kolom Suhu dan pH bisa berisi string 'ERROR', ubah ke numeric
df['Suhu'] = pd.to_numeric(df['Suhu'], errors='coerce')
df['pH']   = pd.to_numeric(df['pH'],   errors='coerce')
df['DO']   = pd.to_numeric(df['DO'],   errors='coerce')

# --- 1b. Sorting berdasarkan Timestamp ---
df = df.sort_values('Timestamp').reset_index(drop=True)

# --- 1c. Hapus duplikat ---
dup_count = df.duplicated(subset=['Timestamp']).sum()
df = df.drop_duplicates(subset=['Timestamp']).reset_index(drop=True)
fprint(f"  [OK] Duplikat dihapus: {dup_count} baris")

# --- 1d. Tangani missing value ---
missing_before = df[FEATURE_COLS].isnull().sum().sum()
df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
missing_after = missing_before
fprint(f"  [OK] Missing value dihapus: {missing_after} baris")

fprint(f"  [OK] Data bersih : {df.shape[0]} baris")
fprint(f"  Rentang waktu : {df['Timestamp'].min()} -> {df['Timestamp'].max()}")
fprint(f"  Durasi data   : {df['Timestamp'].max() - df['Timestamp'].min()}")
fprint("\n  Statistik Deskriptif:")
fprint(df[FEATURE_COLS].describe().round(4).to_string())


# ============================================================
# STEP 2 : NORMALISASI (MIN-MAX SCALER)
# ============================================================
fprint("\n[STEP 2] Normalisasi Min-Max...")

data_raw    = df[FEATURE_COLS].values  # numpy array shape: (N, 3)
scaler      = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data_raw)

fprint(f"  [OK] Scaler fit selesai")
fprint(f"  Min: Suhu={scaler.data_min_[0]:.2f}  pH={scaler.data_min_[1]:.2f}  DO={scaler.data_min_[2]:.2f}")
fprint(f"  Max: Suhu={scaler.data_max_[0]:.2f}  pH={scaler.data_max_[1]:.2f}  DO={scaler.data_max_[2]:.2f}")


# ============================================================
# FUNGSI PEMBANTU
# ============================================================

def create_sequences(data: np.ndarray, window_size: int, horizon: int):
    """
    Membuat pasangan (X, y) menggunakan sliding window.

    Params:
        data        : array (N, 3) — data yang sudah dinormalisasi
        window_size : jumlah timestep sebagai input (lookback window)
        horizon     : jumlah timestep ke depan sebagai target prediksi

    Returns:
        X : shape (samples, window_size, 3)
        y : shape (samples, 3) — kondisi pada timestep ke (t + horizon)
    """
    X, y = [], []
    for i in range(len(data) - window_size - horizon + 1):
        X.append(data[i : i + window_size])               # input window
        y.append(data[i + window_size + horizon - 1])     # target 1 titik
    return np.array(X), np.array(y)


def sequential_split(X: np.ndarray, y: np.ndarray,
                     train_r: float, val_r: float):
    """
    Split sekuensial (tidak random) untuk time series.
    Proporsi: train | val | test
    """
    n       = len(X)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val   = X[n_train : n_train + n_val]
    y_val   = y[n_train : n_train + n_val]
    X_test  = X[n_train + n_val :]
    y_test  = y[n_train + n_val :]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_lstm(window_size: int, n_features: int = 3) -> Sequential:
    """
    Membangun model LSTM sesuai arsitektur penelitian.

    Arsitektur:
        Input -> LSTM(64, return_seq=True) -> Dropout(0.2)
              -> LSTM(32) -> Dropout(0.2)
              -> Dense(16, relu) -> Dense(3)
    """
    model = Sequential([
        Input(shape=(window_size, n_features)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(n_features)   # output: [Suhu, pH, DO]
    ], name=f'LSTM_WS{window_size}')

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model


def build_gru(window_size: int, n_features: int = 3) -> Sequential:
    """
    Membangun model GRU sesuai arsitektur penelitian.

    Arsitektur:
        Input -> GRU(64, return_seq=True) -> Dropout(0.2)
              -> GRU(32) -> Dropout(0.2)
              -> Dense(16, relu) -> Dense(3)
    """
    model = Sequential([
        Input(shape=(window_size, n_features)),
        GRU(64, return_sequences=True),
        Dropout(0.2),
        GRU(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(n_features)   # output: [Suhu, pH, DO]
    ], name=f'GRU_WS{window_size}')

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model


def compute_metrics(y_true_scaled: np.ndarray,
                    y_pred_scaled: np.ndarray,
                    scaler: MinMaxScaler):
    """
    Menghitung MAE, MSE, RMSE, R2 dalam skala asli (inverse transform).

    R2 (Coefficient of Determination):
      - R2 = 1 berarti prediksi sempurna
      - R2 = 0 berarti model tidak lebih baik dari prediksi mean
      - R2 < 0 berarti model lebih buruk dari prediksi mean

    Returns:
        dict dengan key:
          MAE_Suhu/pH/DO, MAE_avg
          MSE_Suhu/pH/DO, MSE_avg
          RMSE_Suhu/pH/DO, RMSE_avg
          R2_Suhu/pH/DO, R2_avg
    """
    y_true = scaler.inverse_transform(y_true_scaled)
    y_pred = scaler.inverse_transform(y_pred_scaled)

    metrics = {}
    mae_list, mse_list, rmse_list, r2_list = [], [], [], []

    for idx, feat in enumerate(['Suhu', 'pH', 'DO']):
        mae  = mean_absolute_error(y_true[:, idx], y_pred[:, idx])
        mse  = mean_squared_error(y_true[:, idx],  y_pred[:, idx])
        rmse = np.sqrt(mse)
        r2   = r2_score(y_true[:, idx], y_pred[:, idx])

        metrics[f'MAE_{feat}']  = round(mae,  6)
        metrics[f'MSE_{feat}']  = round(mse,  6)
        metrics[f'RMSE_{feat}'] = round(rmse, 6)
        metrics[f'R2_{feat}']   = round(r2,   6)

        mae_list.append(mae)
        mse_list.append(mse)
        rmse_list.append(rmse)
        r2_list.append(r2)

    metrics['MAE_avg']  = round(np.mean(mae_list),  6)
    metrics['MSE_avg']  = round(np.mean(mse_list),  6)
    metrics['RMSE_avg'] = round(np.mean(rmse_list), 6)
    metrics['R2_avg']   = round(np.mean(r2_list),   6)

    return metrics, y_true, y_pred


def plot_training_history(history, model_name: str, window_size: int, save_dir: str):
    """
    Plot Training Loss dan Validation Loss per epoch.
    Disimpan sebagai PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'Training History — {model_name} | Window Size = {window_size}\n'
        f'(Window = {window_size}×20 det = {window_size*20//60} menit | '
        f'Horizon = {HORIZON}×20 det = 30 menit)',
        fontsize=12, fontweight='bold', y=1.02
    )

    epochs_range = range(1, len(history.history['loss']) + 1)

    # ---- Loss (MSE) ----
    axes[0].plot(epochs_range, history.history['loss'],
                 color='#3B82F6', linewidth=1.5, label='Training Loss')
    axes[0].plot(epochs_range, history.history['val_loss'],
                 color='#F97316', linewidth=1.5, linestyle='--', label='Validation Loss')
    axes[0].set_title('Loss (MSE)', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))

    # ---- MAE ----
    axes[1].plot(epochs_range, history.history['mae'],
                 color='#3B82F6', linewidth=1.5, label='Training MAE')
    axes[1].plot(epochs_range, history.history['val_mae'],
                 color='#F97316', linewidth=1.5, linestyle='--', label='Validation MAE')
    axes[1].set_title('MAE', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    filename = os.path.join(save_dir, f'training_history_{model_name}_WS{window_size}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    fprint(f"    [OK] Grafik training history: {filename}")


def plot_actual_vs_pred(y_true: np.ndarray, y_pred: np.ndarray,
                        metrics: dict, model_name: str,
                        window_size: int, save_dir: str):
    """
    Plot Actual vs Prediksi untuk ketiga parameter (Suhu, pH, DO).
    """
    param_labels = ['Suhu (°C)', 'pH', 'DO (mg/L)']
    param_keys   = ['Suhu', 'pH', 'DO']
    colors_actual = ['#1E3A5F', '#1A4731', '#4C1D5F']
    colors_pred   = ['#60A5FA', '#34D399', '#C084FC']

    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    fig.suptitle(
        f'Actual vs Prediksi — {model_name} | Window Size = {window_size}\n'
        f'(Prediksi 30 menit ke depan)',
        fontsize=13, fontweight='bold'
    )

    for i, (label, key, c_act, c_pred) in enumerate(
            zip(param_labels, param_keys, colors_actual, colors_pred)):
        mae_val  = metrics[f'MAE_{key}']
        rmse_val = metrics[f'RMSE_{key}']
        r2_val   = metrics[f'R2_{key}']

        axes[i].plot(y_true[:, i], color=c_act,  linewidth=0.9,
                     alpha=0.85, label='Aktual')
        axes[i].plot(y_pred[:, i], color=c_pred, linewidth=0.9,
                     alpha=0.85, linestyle='--', label='Prediksi')
        axes[i].set_title(
            f'{label}   |   MAE={mae_val:.4f}   |   RMSE={rmse_val:.4f}   |   R²={r2_val:.4f}',
            fontsize=10, fontweight='bold'
        )
        axes[i].set_xlabel('Sample Index (Test Set)')
        axes[i].set_ylabel(label)
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    filename = os.path.join(save_dir, f'actual_vs_pred_{model_name}_WS{window_size}.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    fprint(f"    [OK] Grafik actual vs pred: {filename}")


# ============================================================
# STEP 3 : LOOP EKSPERIMEN
# ============================================================
fprint("\n[STEP 3] Memulai Eksperimen (6 total: 2 model × 3 window size)")
fprint("-" * 60)

all_results = []   # Kumpulkan semua hasil untuk tabel akhir

for ws in WINDOW_SIZES:
    fprint(f"\n{'='*60}")
    fprint(f"  WINDOW SIZE = {ws}  ({ws} × 20 det = {ws*20//60} menit lookback)")
    fprint(f"{'='*60}")

    # ----------------------------------------------------------
    # 3a. Buat Sequences
    # ----------------------------------------------------------
    X, y = create_sequences(data_scaled, window_size=ws, horizon=HORIZON)
    fprint(f"\n  Sequence dibuat:")
    fprint(f"    X shape: {X.shape}  (samples, window_size, features)")
    fprint(f"    y shape: {y.shape}  (samples, 3)")

    # ----------------------------------------------------------
    # 3b. Sequential Split 70/20/10
    # ----------------------------------------------------------
    X_train, y_train, X_val, y_val, X_test, y_test = sequential_split(
        X, y, TRAIN_RATIO, VAL_RATIO
    )
    fprint(f"\n  Data split:")
    fprint(f"    Train : {len(X_train):>6} samples")
    fprint(f"    Val   : {len(X_val):>6} samples")
    fprint(f"    Test  : {len(X_test):>6} samples")

    # ----------------------------------------------------------
    # Loop untuk LSTM dan GRU
    # ----------------------------------------------------------
    for model_type in ['LSTM', 'GRU']:
        fprint(f"\n  [{model_type}] Window Size = {ws}")
        fprint(f"  {'-'*50}")

        # --- Bangun model ---
        if model_type == 'LSTM':
            model = build_lstm(ws)
        else:
            model = build_gru(ws)

        fprint(f"    Total parameter: {model.count_params():,}")

        # --- Callback EarlyStopping ---
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=0
        )

        # --- Training ---
        fprint(f"    Training dimulai (max {EPOCHS} epoch, patience={PATIENCE})...")
        t_start = time.time()

        history = model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(X_val, y_val),
            callbacks=[early_stop],
            verbose=2   # Ganti ke 1 jika ingin melihat progress per epoch
        )

        t_end       = time.time()
        train_time  = round(t_end - t_start, 2)
        epoch_run   = len(history.history['loss'])   # Total epoch yang dijalankan
        best_epoch  = early_stop.stopped_epoch - PATIENCE + 1 \
                      if early_stop.stopped_epoch > 0 \
                      else epoch_run

        fprint(f"    [OK] Selesai dalam {train_time:.2f} detik | Epoch berjalan: {epoch_run} | Best epoch: {best_epoch}")

        # --- Prediksi pada Test Set ---
        y_pred_scaled = model.predict(X_test, verbose=0)

        # --- Hitung Metrik (skala asli) ---
        metrics, y_true_orig, y_pred_orig = compute_metrics(
            y_test, y_pred_scaled, scaler
        )

        fprint(f"\n    HASIL EVALUASI (skala asli):")
        fprint(f"    {'Fitur':<12} {'MAE':>10} {'MSE':>12} {'RMSE':>10} {'R2':>10}")
        fprint(f"    {'-'*56}")
        for feat in ['Suhu', 'pH', 'DO']:
            fprint(f"    {feat:<12} {metrics[f'MAE_{feat}']:>10.4f} "
                  f"{metrics[f'MSE_{feat}']:>12.6f} "
                  f"{metrics[f'RMSE_{feat}']:>10.4f} "
                  f"{metrics[f'R2_{feat}']:>10.4f}")
        fprint(f"    {'-'*56}")
        fprint(f"    {'RATA-RATA':<12} {metrics['MAE_avg']:>10.4f} "
              f"{metrics['MSE_avg']:>12.6f} "
              f"{metrics['RMSE_avg']:>10.4f} "
              f"{metrics['R2_avg']:>10.4f}")

        # --- Plot Grafik ---
        plot_training_history(history, model_type, ws,
                              os.path.join(OUTPUT_DIR, 'grafik'))
        plot_actual_vs_pred(y_true_orig, y_pred_orig, metrics,
                            model_type, ws,
                            os.path.join(OUTPUT_DIR, 'grafik'))

        # --- Simpan Model ---
        model_path = os.path.join(OUTPUT_DIR, 'model',
                                  f'{model_type}_WS{ws}.keras')
        model.save(model_path)
        fprint(f"    [OK] Model disimpan: {model_path}")

        # --- Kumpulkan hasil untuk tabel ---
        result_row = {
            'Model'       : model_type,
            'Window Size' : ws,
            'Lookback'    : f'{ws*20//60} menit',
            'Horizon'     : '30 menit',
            # Per fitur — MAE
            'MAE_Suhu'    : metrics['MAE_Suhu'],
            'MAE_pH'      : metrics['MAE_pH'],
            'MAE_DO'      : metrics['MAE_DO'],
            'MAE_avg'     : metrics['MAE_avg'],
            # Per fitur — MSE
            'MSE_Suhu'    : metrics['MSE_Suhu'],
            'MSE_pH'      : metrics['MSE_pH'],
            'MSE_DO'      : metrics['MSE_DO'],
            'MSE_avg'     : metrics['MSE_avg'],
            # Per fitur — RMSE
            'RMSE_Suhu'   : metrics['RMSE_Suhu'],
            'RMSE_pH'     : metrics['RMSE_pH'],
            'RMSE_DO'     : metrics['RMSE_DO'],
            'RMSE_avg'    : metrics['RMSE_avg'],
            # Per fitur — R2
            'R2_Suhu'     : metrics['R2_Suhu'],
            'R2_pH'       : metrics['R2_pH'],
            'R2_DO'       : metrics['R2_DO'],
            'R2_avg'      : metrics['R2_avg'],
            # Training info
            'Training Time (s)': train_time,
            'Epoch Berjalan' : epoch_run,
            'Best Epoch'  : best_epoch,
            'Total Epoch' : EPOCHS,
            'Train Samples': len(X_train),
            'Val Samples'  : len(X_val),
            'Test Samples' : len(X_test),
        }
        all_results.append(result_row)

        tf.keras.backend.clear_session()   # Bersihkan memori GPU/RAM
        fprint()


# ============================================================
# STEP 4 : TABEL HASIL LENGKAP
# ============================================================
fprint("\n" + "=" * 60)
fprint("  STEP 4: REKAP HASIL SELURUH EKSPERIMEN")
fprint("=" * 60)

df_results = pd.DataFrame(all_results)

# Simpan ke Excel
excel_path = os.path.join(OUTPUT_DIR, 'tabel_hasil_eksperimen.xlsx')
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:

    # Sheet 1: Semua hasil
    df_results.to_excel(writer, sheet_name='Semua Hasil', index=False)

    # Sheet 2: Ringkasan per Model & Window Size (untuk Bab IV)
    summary_cols = [
        'Model', 'Window Size', 'Lookback',
        'MAE_Suhu', 'MAE_pH', 'MAE_DO', 'MAE_avg',
        'MSE_Suhu', 'MSE_pH', 'MSE_DO', 'MSE_avg',
        'RMSE_Suhu', 'RMSE_pH', 'RMSE_DO', 'RMSE_avg',
        'R2_Suhu',  'R2_pH',  'R2_DO',  'R2_avg',
        'Training Time (s)', 'Epoch Berjalan', 'Best Epoch'
    ]
    df_results[summary_cols].to_excel(
        writer, sheet_name='Ringkasan Bab IV', index=False
    )

    # Sheet 3: Perbandingan LSTM vs GRU per metrik
    pivot_mae  = df_results.pivot(index='Window Size', columns='Model',
                                  values='MAE_avg').round(6)
    pivot_mse  = df_results.pivot(index='Window Size', columns='Model',
                                  values='MSE_avg').round(6)
    pivot_rmse = df_results.pivot(index='Window Size', columns='Model',
                                  values='RMSE_avg').round(6)
    pivot_r2   = df_results.pivot(index='Window Size', columns='Model',
                                  values='R2_avg').round(6)
    pivot_time = df_results.pivot(index='Window Size', columns='Model',
                                  values='Training Time (s)').round(2)
    pivot_epoch= df_results.pivot(index='Window Size', columns='Model',
                                  values='Best Epoch')

    comparison = pd.concat([pivot_mae, pivot_mse, pivot_rmse, pivot_r2,
                            pivot_time, pivot_epoch],
                           axis=1, keys=['MAE_avg', 'MSE_avg', 'RMSE_avg',
                                         'R2_avg', 'Training Time (s)', 'Best Epoch'])
    comparison.to_excel(writer, sheet_name='Perbandingan LSTM vs GRU')

fprint(f"\n  [OK] Tabel hasil disimpan: {excel_path}")

# Tampilkan di terminal
fprint("\n  +- RINGKASAN HASIL -------------------------------------------------------+")
display_cols = ['Model', 'Window Size', 'MAE_avg', 'MSE_avg', 'RMSE_avg', 'R2_avg',
                'Training Time (s)', 'Epoch Berjalan', 'Best Epoch']
fprint(df_results[display_cols].to_string(index=False))
fprint("  |__-----------------------------------------------------------------------+")

# Tentukan model terbaik berdasarkan MAE_avg terendah
best_row = df_results.loc[df_results['MAE_avg'].idxmin()]
fprint(f"\n  * Model TERBAIK (MAE_avg terendah):")
fprint(f"    -> {best_row['Model']} dengan Window Size = {best_row['Window Size']}")
fprint(f"    -> MAE avg   = {best_row['MAE_avg']:.6f}")
fprint(f"    -> RMSE avg  = {best_row['RMSE_avg']:.6f}")
fprint(f"    -> R2 avg    = {best_row['R2_avg']:.6f}")
fprint(f"    -> Epoch berjalan = {best_row['Epoch Berjalan']} | Best epoch = {best_row['Best Epoch']}")
fprint(f"    -> Training Time = {best_row['Training Time (s)']:.2f} detik")


# ============================================================
# STEP 5 : GRAFIK PERBANDINGAN ANTAR MODEL
# ============================================================
fprint("\n[STEP 5] Membuat grafik perbandingan...")

ws_labels   = [str(ws) for ws in WINDOW_SIZES]
lstm_rows   = df_results[df_results['Model'] == 'LSTM'].sort_values('Window Size')
gru_rows    = df_results[df_results['Model'] == 'GRU'].sort_values('Window Size')

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(
    'Perbandingan LSTM vs GRU - Semua Window Size\n'
    'Prediksi Kualitas Air Kolam Budidaya Ikan Lele (SMIKOLE)',
    fontsize=14, fontweight='bold'
)

bar_w = 0.35
x = np.arange(len(WINDOW_SIZES))

metrics_to_plot = [
    ('MAE_avg',           'MAE Rata-rata',    'MAE',    axes[0, 0]),
    ('MSE_avg',           'MSE Rata-rata',    'MSE',    axes[0, 1]),
    ('RMSE_avg',          'RMSE Rata-rata',   'RMSE',   axes[0, 2]),
    ('R2_avg',            'R2 Rata-rata',     'R2',     axes[1, 0]),
    ('Training Time (s)', 'Training Time',    'Detik',  axes[1, 1]),
]
# Sembunyikan axes kosong di posisi [1,2]
axes[1, 2].set_visible(False)

for col, title, ylabel, ax in metrics_to_plot:
    bars_lstm = ax.bar(x - bar_w/2, lstm_rows[col].values,
                       bar_w, label='LSTM', color=COLORS['LSTM'],
                       alpha=0.85, edgecolor='white', linewidth=0.5)
    bars_gru  = ax.bar(x + bar_w/2, gru_rows[col].values,
                       bar_w, label='GRU',  color=COLORS['GRU'],
                       alpha=0.85, edgecolor='white', linewidth=0.5)

    # Label nilai di atas bar
    for bar in bars_lstm:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                f'{h:.4f}', ha='center', va='bottom', fontsize=7.5)
    for bar in bars_gru:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                f'{h:.4f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.set_xlabel('Window Size')
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([f'WS={ws}' for ws in WINDOW_SIZES])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
comparison_path = os.path.join(OUTPUT_DIR, 'grafik', 'perbandingan_lstm_vs_gru.png')
plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
plt.close()
fprint(f"  [OK] Grafik perbandingan: {comparison_path}")


# ============================================================
# STEP 6 : GRAFIK PENGARUH WINDOW SIZE
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    'Pengaruh Window Size terhadap Performa Model\n'
    'SMIKOLE - Prediksi Kualitas Air',
    fontsize=13, fontweight='bold'
)

ws_vals   = [30, 60, 90]
axes_flat = axes.flatten()

for ax, (col, title, ylabel) in zip(axes_flat, [
    ('MAE_avg',           'MAE Rata-rata vs Window Size',      'MAE'),
    ('RMSE_avg',          'RMSE Rata-rata vs Window Size',     'RMSE'),
    ('R2_avg',            'R\u00b2 Rata-rata vs Window Size',        'R\u00b2'),
    ('Training Time (s)', 'Training Time vs Window Size',      'Waktu (detik)'),
]):
    ax.plot(ws_vals, lstm_rows[col].values, 'o-',
            color=COLORS['LSTM'], linewidth=2, markersize=8, label='LSTM')
    ax.plot(ws_vals, gru_rows[col].values,  's--',
            color=COLORS['GRU'],  linewidth=2, markersize=8, label='GRU')

    for ws_v, lv, gv in zip(ws_vals, lstm_rows[col].values, gru_rows[col].values):
        ax.annotate(f'{lv:.4f}', (ws_v, lv),
                    textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=8, color=COLORS['LSTM'])
        ax.annotate(f'{gv:.4f}', (ws_v, gv),
                    textcoords='offset points', xytext=(0, -14),
                    ha='center', fontsize=8, color=COLORS['GRU'])

    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.set_xlabel('Window Size')
    ax.set_ylabel(ylabel)
    ax.set_xticks(ws_vals)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
ws_effect_path = os.path.join(OUTPUT_DIR, 'grafik', 'pengaruh_window_size.png')
plt.savefig(ws_effect_path, dpi=150, bbox_inches='tight')
plt.close()
fprint(f"  [OK] Grafik pengaruh window size: {ws_effect_path}")


# ============================================================
# SELESAI
# ============================================================
fprint("\n" + "=" * 60)
fprint("  EKSPERIMEN SELESAI")
fprint("=" * 60)
fprint(f"\n  Output tersedia di: {OUTPUT_DIR}")
fprint("  |---- tabel_hasil_eksperimen.xlsx")
fprint("  |---- grafik/")
fprint("  |   |---- training_history_LSTM_WS30.png")
fprint("  |   |---- training_history_LSTM_WS60.png")
fprint("  |   |---- training_history_LSTM_WS90.png")
fprint("  |   |---- training_history_GRU_WS30.png")
fprint("  |   |---- training_history_GRU_WS60.png")
fprint("  |   |---- training_history_GRU_WS90.png")
fprint("  |   |---- actual_vs_pred_LSTM_WS30.png")
fprint("  |   |---- actual_vs_pred_LSTM_WS60.png")
fprint("  |   |---- actual_vs_pred_LSTM_WS90.png")
fprint("  |   |---- actual_vs_pred_GRU_WS30.png")
fprint("  |   |---- actual_vs_pred_GRU_WS60.png")
fprint("  |   |---- actual_vs_pred_GRU_WS90.png")
fprint("  |   |---- perbandingan_lstm_vs_gru.png")
fprint("  |   |__-- pengaruh_window_size.png")
fprint("  |__-- model/")
fprint("      |---- LSTM_WS30.keras")
fprint("      |---- LSTM_WS60.keras")
fprint("      |---- LSTM_WS90.keras")
fprint("      |---- GRU_WS30.keras")
fprint("      |---- GRU_WS60.keras")
fprint("      |__-- GRU_WS90.keras")
fprint()
