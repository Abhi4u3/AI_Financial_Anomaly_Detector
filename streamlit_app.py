import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from utils import transform_with_scaler
from detect import sequence_mse
import matplotlib.pyplot as plt


st.set_page_config(page_title="Financial Anomaly Detector", layout="wide")

# ==== Load Model & Scaler ====
@st.cache_resource
def load_artifacts():
    model = load_model("models/lstm_autoencoder.h5", compile=False)
    scaler = joblib.load("models/scaler.joblib")
    return model, scaler

model, scaler = load_artifacts()

st.title("💰 Financial Anomaly Detector (LSTM Autoencoder)")
st.write("Detect anomalies in credit card transactions using a trained deep learning model.")

# ==== File Upload ====
uploaded_file = st.file_uploader("Upload transaction CSV (same format as training set)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("🔍 Uploaded Data Preview")
    st.dataframe(df.head())

    # Select features
    features = [c for c in df.columns if c.startswith('V')] + ['Amount']
    data = df[features].values

    # Convert to windows
    window_size = model.input_shape[1]
    sequences = []
    for i in range(len(df) - window_size):
        window = data[i:i + window_size]
        sequences.append(window)
    sequences = np.array(sequences)

    st.write(f"Total sequences created: **{len(sequences)}**")

    # Scale
    sequences_scaled = transform_with_scaler(sequences, scaler)

    # Predict
    st.subheader("🔧 Running anomaly detection...")
    reconstructed = model.predict(sequences_scaled, verbose=0)
    errors = sequence_mse(sequences_scaled, reconstructed)

    # Threshold
    threshold = np.percentile(errors, 99)
    anomaly_flags = errors > threshold

    st.write(f"Threshold (99th percentile): **{threshold:.4f}**")
    st.write(f"Detected anomalies: **{anomaly_flags.sum()}**")

    # Show anomaly table
    df_result = pd.DataFrame({
        "seq_index": np.arange(len(errors)),
        "reconstruction_error": errors,
        "is_anomaly": anomaly_flags
    })

    st.subheader("📊 Anomaly Results Table")
    st.dataframe(df_result)

    # Plot
    st.subheader("📈 Reconstruction Error Plot")
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(errors, label="Reconstruction Error")
    ax.axhline(threshold, color="red", linestyle="--", label="Threshold")
    ax.scatter(np.where(anomaly_flags)[0], errors[anomaly_flags], color="red", label="Anomalies")
    ax.legend()
    st.pyplot(fig)

    st.success("Analysis complete!")
