"""
automate_Muhammad-Habib-Nur-Aiman.py
====================================
Script otomatisasi preprocessing dataset Online Payments Fraud Detection.
Mengonversi tahapan eksperimen dari Jupyter Notebook menjadi pipeline otomatis.

Tahapan Preprocessing:
1. Load dataset
2. Drop kolom yang tidak relevan (nameOrig, nameDest, isFlaggedFraud)
3. Feature Engineering (selisih saldo pengirim, penerima, anomali amount)
4. One-Hot Encoding pada kolom 'type'
5. Train-Test Split (80:20) dengan stratifikasi
6. Scaling fitur numerik menggunakan StandardScaler
7. Simpan output ke file CSV

Sumber Dataset:
- https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset

Cara Menjalankan:
    python automate_Muhammad-Habib-Nur-Aiman.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import sys


# ============================================================
# KONFIGURASI
# ============================================================
RAW_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data_core_training.csv')
OUTPUT_DIR = os.path.dirname(__file__)

COLS_TO_DROP = ['nameOrig', 'nameDest', 'isFlaggedFraud']
NUMERIC_FEATURES = [
    'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
    'oldbalanceDest', 'newbalanceDest',
    'balance_diff_orig', 'balance_diff_dest', 'amount_vs_balance'
]
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ============================================================
# FUNGSI-FUNGSI PREPROCESSING
# ============================================================

def load_data(filepath):
    """
    Tahap 1: Memuat dataset dari file CSV.
    
    Parameters:
        filepath (str): Path ke file CSV dataset.
    
    Returns:
        pd.DataFrame: DataFrame yang berisi dataset mentah.
    """
    print(f"[1/7] Memuat dataset dari '{filepath}'...")
    
    if not os.path.exists(filepath):
        print(f"  [ERROR] File tidak ditemukan: {filepath}")
        sys.exit(1)
    
    df = pd.read_csv(filepath)
    print(f"  Dataset berhasil dimuat: {df.shape[0]:,} baris x {df.shape[1]} kolom")
    return df


def drop_irrelevant_columns(df, columns_to_drop):
    """
    Tahap 2: Menghapus kolom yang tidak relevan untuk pemodelan.
    
    Kolom yang dihapus:
    - nameOrig & nameDest: ID unik pelanggan, tidak informatif untuk model.
    - isFlaggedFraud: Flag dari sistem lama, bukan fitur independen.
    
    Parameters:
        df (pd.DataFrame): DataFrame input.
        columns_to_drop (list): Daftar nama kolom yang akan dihapus.
    
    Returns:
        pd.DataFrame: DataFrame tanpa kolom yang dihapus.
    """
    print(f"[2/7] Menghapus kolom tidak relevan: {columns_to_drop}...")
    df_clean = df.drop(columns=columns_to_drop)
    print(f"  Shape setelah drop: {df_clean.shape}")
    return df_clean


def feature_engineering(df):
    """
    Tahap 3: Membuat fitur baru berdasarkan analisis EDA.
    
    Fitur baru:
    - balance_diff_orig: Selisih saldo pengirim (uang keluar).
    - balance_diff_dest: Selisih saldo penerima (uang masuk).
    - amount_vs_balance: Anomali antara nominal transaksi vs uang yang keluar.
    
    Parameters:
        df (pd.DataFrame): DataFrame input.
    
    Returns:
        pd.DataFrame: DataFrame dengan fitur tambahan.
    """
    print("[3/7] Membuat fitur baru (Feature Engineering)...")
    df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    df['amount_vs_balance'] = df['amount'] - df['balance_diff_orig']
    print(f"  3 fitur baru ditambahkan: balance_diff_orig, balance_diff_dest, amount_vs_balance")
    return df


def encode_categorical(df):
    """
    Tahap 4: Melakukan One-Hot Encoding pada kolom kategorikal 'type'.
    
    Tipe transaksi yang di-encode:
    - CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER
    
    Parameters:
        df (pd.DataFrame): DataFrame input.
    
    Returns:
        pd.DataFrame: DataFrame dengan kolom 'type' yang sudah di-encode.
    """
    print("[4/7] Melakukan One-Hot Encoding pada kolom 'type'...")
    df_encoded = pd.get_dummies(df, columns=['type'], prefix='type', dtype=int)
    new_cols = [c for c in df_encoded.columns if c.startswith('type_')]
    print(f"  Kolom baru hasil encoding: {new_cols}")
    return df_encoded


def split_data(df, test_size, random_state):
    """
    Tahap 5: Memisahkan fitur (X) dan label (y), lalu membagi data
    menjadi Train dan Test set dengan stratifikasi.
    
    Stratifikasi memastikan rasio Fraud/Normal tetap terjaga
    di kedua subset (train dan test).
    
    Parameters:
        df (pd.DataFrame): DataFrame input yang sudah di-encode.
        test_size (float): Proporsi data test (0.2 = 20%).
        random_state (int): Seed untuk reproduktifitas.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print(f"[5/7] Membagi data menjadi Train ({int((1-test_size)*100)}%) dan Test ({int(test_size*100)}%)...")
    
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"  X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_test : {X_test.shape}  | y_test : {y_test.shape}")
    print(f"  Rasio Fraud di Train: {y_train.mean()*100:.2f}%")
    print(f"  Rasio Fraud di Test : {y_test.mean()*100:.2f}%")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test, numeric_features):
    """
    Tahap 6: Melakukan standarisasi (scaling) pada fitur numerik
    menggunakan StandardScaler.
    
    PENTING: Scaler di-fit HANYA pada data train untuk mencegah data leakage.
    Data test hanya di-transform menggunakan parameter dari data train.
    
    Parameters:
        X_train (pd.DataFrame): Fitur data training.
        X_test (pd.DataFrame): Fitur data testing.
        numeric_features (list): Daftar kolom numerik yang akan di-scale.
    
    Returns:
        tuple: (X_train_scaled, X_test_scaled)
    """
    print("[6/7] Melakukan StandardScaler pada fitur numerik...")
    
    scaler = StandardScaler()
    X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
    X_test[numeric_features] = scaler.transform(X_test[numeric_features])
    
    print(f"  {len(numeric_features)} fitur berhasil di-scale.")
    return X_train, X_test


def save_output(X_train, X_test, y_train, y_test, output_dir):
    """
    Tahap 7: Menyimpan hasil preprocessing ke file CSV.
    
    Output:
    - X_train.csv, X_test.csv: Fitur yang sudah diproses.
    - y_train.csv, y_test.csv: Label target.
    
    Parameters:
        X_train, X_test, y_train, y_test: Data hasil preprocessing.
        output_dir (str): Direktori penyimpanan output.
    """
    print(f"[7/7] Menyimpan hasil preprocessing ke '{output_dir}'...")
    
    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    
    print(f"  X_train.csv: {X_train.shape}")
    print(f"  X_test.csv : {X_test.shape}")
    print(f"  y_train.csv: {y_train.shape}")
    print(f"  y_test.csv : {y_test.shape}")


# ============================================================
# FUNGSI UTAMA (PIPELINE)
# ============================================================

def run_preprocessing_pipeline(raw_data_path=RAW_DATA_PATH, output_dir=OUTPUT_DIR):
    """
    Menjalankan seluruh pipeline preprocessing secara otomatis.
    
    Pipeline ini mengonversi tahapan eksperimen dari Jupyter Notebook
    ke dalam script otomatis yang dapat dijalankan via CLI atau GitHub Actions.
    
    Parameters:
        raw_data_path (str): Path ke file CSV dataset mentah.
        output_dir (str): Direktori penyimpanan output.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) - Data yang siap dilatih.
    """
    print("=" * 60)
    print("  PIPELINE PREPROCESSING OTOMATIS")
    print("  Dataset: Online Payments Fraud Detection")
    print("  Oleh   : Muhammad Habib Nur Aiman")
    print("=" * 60)
    
    # Tahap 1: Load data
    df = load_data(raw_data_path)
    
    # Tahap 2: Drop kolom tidak relevan
    df = drop_irrelevant_columns(df, COLS_TO_DROP)
    
    # Tahap 3: Feature Engineering
    df = feature_engineering(df)
    
    # Tahap 4: Encoding
    df = encode_categorical(df)
    
    # Tahap 5: Split data
    X_train, X_test, y_train, y_test = split_data(df, TEST_SIZE, RANDOM_STATE)
    
    # Tahap 6: Scaling
    X_train, X_test = scale_features(X_train, X_test, NUMERIC_FEATURES)
    
    # Tahap 7: Simpan output
    save_output(X_train, X_test, y_train, y_test, output_dir)
    
    print("\n" + "=" * 60)
    print("  PREPROCESSING SELESAI!")
    print("  Data siap digunakan untuk tahap modelling (Kriteria 2).")
    print("=" * 60)
    
    return X_train, X_test, y_train, y_test


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    run_preprocessing_pipeline()
