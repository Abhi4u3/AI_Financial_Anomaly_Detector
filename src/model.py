from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras import regularizers

def build_lstm_autoencoder(window_size, n_features, latent_dim=16):
    """
    Simple LSTM Autoencoder:
      encoder: LSTM -> latent vector
      decoder: RepeatVector -> LSTM (return_sequences=True) -> TimeDistributed(Dense)
    """
    inputs = Input(shape=(window_size, n_features))
    x = LSTM(64, activation='tanh', return_sequences=True)(inputs)
    x = LSTM(32, activation='tanh')(x)
    latent = Dense(latent_dim, activation='relu', name='latent')(x)

    x = RepeatVector(window_size)(latent)
    x = LSTM(32, activation='tanh', return_sequences=True)(x)
    x = LSTM(64, activation='tanh', return_sequences=True)(x)
    outputs = TimeDistributed(Dense(n_features))(x)

    model = Model(inputs, outputs, name='lstm_autoencoder')
    model.compile(optimizer='adam', loss='mse')
    return model
