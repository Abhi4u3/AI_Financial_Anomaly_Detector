import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import joblib

def save_numpy(path, arr):
    np.save(path, arr)

def load_numpy(path):
    return np.load(path)

def fit_scaler(train_array):

    ns, ws, nf = train_array.shape
    flat = train_array.reshape(-1, nf)
    scaler = StandardScaler()
    scaler.fit(flat)
    return scaler

def transform_with_scaler(arr, scaler):
    ns, ws, nf = arr.shape
    flat = arr.reshape(-1, nf)
    flat_t = scaler.transform(flat)
    return flat_t.reshape(ns, ws, nf)

def plot_reconstruction_errors(errors, y_true=None, title="Reconstruction error"):
    plt.figure(figsize=(8,4))
    plt.plot(errors, marker='.', linestyle='none', alpha=0.6)
    plt.title(title)
    plt.xlabel('Sequence index')
    plt.ylabel('Reconstruction MSE')
    if y_true is not None:
        anomalies_idx = np.where(y_true==1)[0]
        if anomalies_idx.size>0:
            plt.scatter(anomalies_idx, errors[anomalies_idx], color='r', label='True anomaly')
            plt.legend()
    plt.tight_layout()
    plt.show()
