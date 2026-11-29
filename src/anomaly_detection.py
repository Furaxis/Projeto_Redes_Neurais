import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "db" / "creditcard.csv"
MODEL_PATH = BASE_DIR / "base" / "autoencoder_model.keras"
SCALER_PATH = BASE_DIR / "base" / "scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "base" / "threshold.pkl"

df = pd.read_csv(DATA_PATH)

X = df.drop(['Class', 'Time'], axis=1).values
y = df['Class'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_normal = X_scaled[y == 0]
X_fraud = X_scaled[y == 1]

X_train, X_val = train_test_split(X_normal, test_size=0.2, random_state=42)

input_dim = X_train.shape[1]
encoding_dim = 16

input_layer = layers.Input(shape=(input_dim,))
encoded = layers.Dense(encoding_dim, activation='relu')(input_layer)
decoded = layers.Dense(input_dim, activation='linear')(encoded)

autoencoder = models.Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

autoencoder.fit(X_train, X_train, epochs=20, batch_size=256,
                validation_data=(X_val, X_val), verbose=0)

def reconstruction_error(model, data):
    preds = model.predict(data, verbose=0)
    return np.mean(np.square(data - preds), axis=1)

train_errors = reconstruction_error(autoencoder, X_train)
val_errors = reconstruction_error(autoencoder, X_val)
fraud_errors = reconstruction_error(autoencoder, X_fraud)

threshold = np.percentile(train_errors, 95)

X_test = np.vstack([X_val, X_fraud])
y_test = np.hstack([np.zeros(len(X_val)), np.ones(len(X_fraud))])
test_errors = reconstruction_error(autoencoder, X_test)
y_pred = (test_errors > threshold).astype(int)

print(f"ROC-AUC: {roc_auc_score(y_test, test_errors):.4f}")
print(f"F1: {f1_score(y_test, y_pred):.4f}")
print(f"Threshold (95%): {threshold:.6f}")

import joblib
autoencoder.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(threshold, THRESHOLD_PATH)
print("Modelo, scaler e threshold salvos em src/base/")
