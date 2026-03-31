import os
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from model import build_lstm_autoencoder
from utils import load_numpy, fit_scaler, transform_with_scaler
import joblib

PROCESSED_DIR = "../data/processed"
MODEL_DIR = "../models"
BATCH_SIZE = 64
EPOCHS = 50

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    X_train = load_numpy(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val = load_numpy(os.path.join(PROCESSED_DIR, "X_val.npy"))

    print("Shapes:", X_train.shape, X_val.shape)
    scaler = fit_scaler(X_train)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    X_train_s = transform_with_scaler(X_train, scaler)
    X_val_s = transform_with_scaler(X_val, scaler)

    window_size = X_train_s.shape[1]
    n_features = X_train_s.shape[2]
    model = build_lstm_autoencoder(window_size, n_features, latent_dim=16)
    model.summary()

    checkpoint_path = os.path.join(MODEL_DIR, "lstm_autoencoder.h5")
    cb_checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss', verbose=1)
    cb_early = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

    history = model.fit(
        X_train_s, X_train_s,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val_s, X_val_s),
        callbacks=[cb_checkpoint, cb_early],
        verbose=2
    )
    
    np.save(os.path.join(MODEL_DIR, "history.npy"), history.history)
    print("Training finished. Model saved to:", checkpoint_path)

if __name__ == "__main__":
    main()
