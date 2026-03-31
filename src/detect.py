import os
import numpy as np
import joblib
from utils import load_numpy, plot_reconstruction_errors, transform_with_scaler
from tensorflow.keras.models import load_model
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

MODEL_DIR = "../models"
PROCESSED_DIR = "../data/processed"

def sequence_mse(original, reconstructed):
    return np.mean((original - reconstructed) ** 2, axis=(1,2))

def main():
    X_test = load_numpy(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test = load_numpy(os.path.join(PROCESSED_DIR, "y_test.npy"))

    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    model = load_model(os.path.join(MODEL_DIR, "lstm_autoencoder.h5"), compile=False)

    X_test_s = transform_with_scaler(X_test, scaler)

    X_rec = model.predict(X_test_s, batch_size=128)
    errors = sequence_mse(X_test_s, X_rec)

    normal_errors = errors[y_test == 0]
    thresh = np.percentile(normal_errors, 99.0)  # 99th percentile
    print(f"Chosen threshold (99th percentile of normal errors): {thresh:.6f}")

    y_pred = (errors > thresh).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    try:
        auc = roc_auc_score(y_test, errors)
    except:
        auc = None

    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC (error as score): {auc}")

    plot_reconstruction_errors(errors, y_true=y_test, title=f"Reconstruction errors (thresh={thresh:.6f})")

    top_idx = np.argsort(errors)[-20:][::-1]
    for idx in top_idx[:10]:
        print(f"Idx {idx}: error={errors[idx]:.6f}, true_label={y_test[idx]}")

if __name__ == "__main__":
    main()
