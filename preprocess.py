"""
preprocess.py — Adaptive IoMT Anomaly Detection Preprocessor
-------------------------------------------------------------
Works with ANY CSV file automatically:
  - Auto-detects numeric feature columns
  - Drops non-numeric / identifier columns intelligently
  - Handles missing values, constant columns, mixed types
  - Scales features and trains an LSTM Autoencoder
  - Logs everything to MLflow
"""

import os
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.keras
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from config import MLFLOW_TRACKING_URI, ARTIFACT_DIR
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# ── Hyperparameters ───────────────────────────────────────────────────────────

SEQUENCE_LEN  = 30
LATENT_DIM    = 16
EPOCHS        = 20
BATCH_SIZE    = 32
VALIDATION    = 0.1
TEST_SPLIT    = 0.2
ANOMALY_PCT   = 95
EXPERIMENT    = "IoT_Anomaly_Detection"


# ── Column intelligence ───────────────────────────────────────────────────────

_ID_PATTERNS = [
    "id", "index", "label", "class", "target", "uuid", "guid",
    "timestamp", "time", "date", "datetime", "created", "updated",
]

def _is_id_like(col: str) -> bool:
    c = col.lower().strip()
    return any(p in c for p in _ID_PATTERNS)


def select_features(df: pd.DataFrame) -> list[str]:
    """
    Return columns suitable as autoencoder input features.
    Rules: numeric, non-constant, non-identifier, < 50% missing.
    """
    candidates = []
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().mean() > 0.5:
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        if _is_id_like(col):
            continue
        candidates.append(col)
    return candidates


# ── Sequence builder ──────────────────────────────────────────────────────────

def make_sequences(data: np.ndarray, seq_len: int) -> np.ndarray:
    """Slide a window of seq_len rows over data to create 3-D sequences."""
    if len(data) <= seq_len:
        raise ValueError(
            f"Dataset has only {len(data)} rows but SEQUENCE_LEN={seq_len}. "
            "Provide more data or reduce SEQUENCE_LEN in preprocess.py."
        )
    return np.array([data[i : i + seq_len] for i in range(len(data) - seq_len)])


# ── Model ─────────────────────────────────────────────────────────────────────

def build_autoencoder(seq_len: int, n_features: int, latent_dim: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(seq_len, n_features))

    # Encoder
    x = tf.keras.layers.LSTM(latent_dim * 2, return_sequences=False)(inp)
    encoded = tf.keras.layers.RepeatVector(seq_len)(x)

    # Decoder
    x = tf.keras.layers.LSTM(latent_dim * 2, return_sequences=True)(encoded)
    out = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(n_features)
    )(x)

    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model


# ── Main entry point ──────────────────────────────────────────────────────────

def train_and_evaluate(csv_path: str, filename: str) -> bool:
    """
    Full pipeline for one CSV file.
    Returns True on success, False on any error.
    """
    print(f"\n  Loading : {filename}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  [ERROR] Could not read CSV: {e}")
        return False

    print(f"  Shape   : {df.shape[0]} rows × {df.shape[1]} columns")

    feature_cols = select_features(df)
    if len(feature_cols) == 0:
        print("  [ERROR] No usable numeric feature columns found.")
        return False

    print(f"  Features: {len(feature_cols)} selected → {feature_cols[:8]}"
          + (" ..." if len(feature_cols) > 8 else ""))

    X_raw = df[feature_cols].copy()
    X_raw = X_raw.apply(pd.to_numeric, errors="coerce")
    X_raw = X_raw.fillna(X_raw.median(numeric_only=True))
    X_raw = X_raw.dropna(axis=1, how="all")
    feature_cols = list(X_raw.columns)

    if X_raw.shape[1] == 0:
        print("  [ERROR] All feature columns became NaN after coercion.")
        return False

    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_raw.values)

    try:
        sequences = make_sequences(X_scaled, SEQUENCE_LEN)
    except ValueError as e:
        print(f"  [ERROR] {e}")
        return False

    n_features = sequences.shape[2]
    print(f"  Sequences: {sequences.shape}  (samples × time_steps × features)")

    X_train, X_test = train_test_split(sequences, test_size=TEST_SPLIT, shuffle=False)

    mlflow.set_experiment(experiment_name=EXPERIMENT)
    mlflow.set_experiment_tag("artifact_location", ARTIFACT_DIR)

    with mlflow.start_run(run_name=filename):

        mlflow.log_params({
            "source_file"  : filename,
            "rows"         : df.shape[0],
            "n_features"   : n_features,
            "feature_cols" : ",".join(feature_cols),
            "sequence_len" : SEQUENCE_LEN,
            "latent_dim"   : LATENT_DIM,
            "epochs"       : EPOCHS,
            "batch_size"   : BATCH_SIZE,
        })

        model = build_autoencoder(SEQUENCE_LEN, n_features, LATENT_DIM)
        print(f"\n  Training autoencoder  ({EPOCHS} epochs) ...")

        history = model.fit(
            X_train, X_train,
            epochs           = EPOCHS,
            batch_size       = BATCH_SIZE,
            validation_split = VALIDATION,
            verbose          = 0,
        )

        for epoch, loss in enumerate(history.history["loss"]):
            mlflow.log_metric("train_loss", loss, step=epoch)
        if "val_loss" in history.history:
            for epoch, loss in enumerate(history.history["val_loss"]):
                mlflow.log_metric("val_loss", loss, step=epoch)

        final_train_loss = history.history["loss"][-1]
        print(f"  Final train loss : {final_train_loss:.6f}")

        X_pred = model.predict(X_test, verbose=0)
        mse    = np.mean(np.power(X_test - X_pred, 2), axis=(1, 2))

        recon_mean = float(np.mean(mse))
        recon_std  = float(np.std(mse))
        threshold  = float(np.percentile(mse, ANOMALY_PCT))
        anomalies  = int(np.sum(mse > threshold))
        anomaly_rt = round(anomalies / len(mse) * 100, 2)

        print(f"  Reconstruction mean : {recon_mean:.6f}")
        print(f"  Reconstruction std  : {recon_std:.6f}")
        print(f"  Anomaly threshold   : {threshold:.6f}  ({ANOMALY_PCT}th pct)")
        print(f"  Anomalies detected  : {anomalies} / {len(mse)}  ({anomaly_rt} %)")

        mlflow.log_metrics({
            "train_loss_final"        : final_train_loss,
            "test_reconstruction_mean": recon_mean,
            "test_reconstruction_std" : recon_std,
            "anomaly_threshold"       : threshold,
            "anomalies_detected"      : anomalies,
            "anomaly_rate_pct"        : anomaly_rt,
        })

        mlflow.keras.log_model(model, artifact_path="autoencoder")
        print("  Model logged to MLflow ✓")

    return True
