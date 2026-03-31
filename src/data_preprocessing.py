import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from utils import save_numpy, fit_scaler, transform_with_scaler

RAW_CSV = "../data/raw/creditcard.csv"
PROCESSED_DIR = "../data/processed"
WINDOW_SIZE = 30        
SLIDE_STEP = 5
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1

def load_csv(path):
    df = pd.read_csv(path)
    if 'Time' in df.columns:
        df = df.sort_values('Time').reset_index(drop=True)
    return df

def build_sequences(df, window_size=30, step=1):
    """
    Build overlapping windows from dataframe.
    We'll use features V1..V28 and Amount.
    Returns sequences (num_seq, window_size, n_features) and labels (if any) per sequence:
    label = 1 if any transaction in the window is fraud, else 0.
    """
    features = [c for c in df.columns if c.startswith('V')] + ['Amount']
    data = df[features].values
    labels = df['Class'].values if 'Class' in df.columns else np.zeros(len(df), dtype=int)

    seqs = []
    seq_labels = []
    n = len(df)
    for start in tqdm(range(0, n - window_size + 1, step), desc="Building sequences"):
        end = start + window_size
        window = data[start:end]
        window_label = 1 if labels[start:end].sum() > 0 else 0
        seqs.append(window)
        seq_labels.append(window_label)
    seqs = np.array(seqs)
    seq_labels = np.array(seq_labels)
    return seqs, seq_labels

def split_and_save(X, y, processed_dir=PROCESSED_DIR):
    os.makedirs(processed_dir, exist_ok=True)
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    val_relative = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=val_relative, random_state=RANDOM_STATE, stratify=y_trainval)
    X_train_norm = X_train[y_train == 0]
    X_val_norm = X_val[y_val == 0]
    print(f"Train sequences: {len(X_train)} (normal only used: {len(X_train_norm)})")
    print(f"Val sequences: {len(X_val)} (normal only used: {len(X_val_norm)})")
    print(f"Test sequences: {len(X_test)} (anomalies: {y_test.sum()})")

    save_numpy(os.path.join(processed_dir, "X_train.npy"), X_train_norm)
    save_numpy(os.path.join(processed_dir, "X_val.npy"), X_val_norm)
    save_numpy(os.path.join(processed_dir, "X_test.npy"), X_test)
    save_numpy(os.path.join(processed_dir, "y_test.npy"), y_test)
    print("Saved processed arrays.")

def main():
    print("Loading CSV...")
    df = load_csv(RAW_CSV)
    print("Building sequences...")
    X, y = build_sequences(df, window_size=WINDOW_SIZE, step=SLIDE_STEP)
    split_and_save(X, y)

if __name__ == "__main__":
    main()
