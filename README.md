# IoMT Anomaly Detection Pipeline

An automated machine learning pipeline that detects anomalies in **Internet of Medical Things (IoMT)** sensor data. Drop a CSV into a folder — the pipeline trains an LSTM Autoencoder, evaluates it, logs everything to MLflow, and registers the best model. No manual steps.

---

## What it does

Medical IoT devices generate continuous streams of sensor readings. Anomalies in that data — unusual spikes, drops, or patterns — can indicate device faults or clinically significant events. This pipeline:

- Watches a folder for new CSV files
- Automatically identifies numeric sensor features (no schema config needed)
- Trains an **LSTM Autoencoder** on each new dataset
- Flags anomalies based on reconstruction error
- Tracks every experiment in **MLflow**
- Registers the best-performing model with a `champion` alias
- Serves the MLflow dashboard over the local network

---

## Project Structure

```
IoMT-Anomaly-Detection/
│
├── config.py           # MLflow paths and storage config
├── pipeline.py         # File watcher — entry point
├── preprocess.py       # Feature selection, training, MLflow logging
├── register_model.py   # Model registry and champion alias management
├── requirements.txt
└── data/               # Drop CSV files here
```

---

## How it works

```
data/*.csv
    │
    ▼
pipeline.py          ← polls every 10 seconds, MD5 deduplication
    │
    ▼
preprocess.py        ← auto-detects features, trains LSTM Autoencoder
    │
    ├── logs metrics, params, model → MLflow
    │
    ▼
register_model.py    ← finds best run, registers as "champion"
    │
    ▼
MLflow UI            ← view at http://<your-ip>:8080
```

**Anomaly detection approach:** The autoencoder learns to reconstruct normal sensor patterns. At inference time, sequences with reconstruction error above the 95th percentile are flagged as anomalies. This is fully unsupervised — no labelled data required.

---

## Model Architecture

```
Input (30 timesteps × n_features)
    │
    ▼
LSTM Encoder  →  Bottleneck (latent_dim=16)
    │
    ▼
RepeatVector
    │
    ▼
LSTM Decoder  →  TimeDistributed Dense
    │
    ▼
Reconstructed sequence
```

Anomaly score = MSE between input and reconstruction.

---

## Quickstart

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Set MLflow storage path**

Edit `config.py` and set `MLFLOW_DIR` to wherever you want runs stored:

```python
MLFLOW_DIR = r"C:\path\to\your\mlruns"   # Windows
# MLFLOW_DIR = "/home/user/mlruns"        # Linux / Mac
```

**3. Set environment variable (one-time)**

```powershell
# Windows PowerShell
[System.Environment]::SetEnvironmentVariable("MLFLOW_TRACKING_URI", "file:///C:/path/to/mlruns", "User")
```

```bash
# Linux / Mac
export MLFLOW_TRACKING_URI="file:///home/user/mlruns"
```

**4. Start MLflow UI**

```bash
mlflow ui --host 0.0.0.0 --port 8080
```

Open `http://localhost:8080` in your browser.

**5. Run the pipeline**

```bash
python pipeline.py
```

**6. Drop a CSV into the `data/` folder**

Training starts within 10 seconds. Watch the terminal output.

---

## Configuration

All hyperparameters are at the top of `preprocess.py`:

| Parameter      | Default | Description                              |
|----------------|---------|------------------------------------------|
| `SEQUENCE_LEN` | 30      | Timesteps per LSTM input window          |
| `LATENT_DIM`   | 16      | Autoencoder bottleneck size              |
| `EPOCHS`       | 20      | Training epochs per dataset              |
| `BATCH_SIZE`   | 32      | —                                        |
| `TEST_SPLIT`   | 0.2     | Fraction of data held out for evaluation |
| `ANOMALY_PCT`  | 95      | Percentile threshold for anomaly flagging|

---

## MLflow Tracking

Every run logs:

| Metric                     | Description                              |
|----------------------------|------------------------------------------|
| `test_reconstruction_mean` | Mean MSE on test set (ranking metric)    |
| `test_reconstruction_std`  | Std deviation of reconstruction error    |
| `anomaly_threshold`        | 95th percentile reconstruction error     |
| `anomalies_detected`       | Count of flagged anomalous sequences     |
| `anomaly_rate_pct`         | % of test sequences flagged              |
| `train_loss_final`         | Final training epoch loss                |

The best model across all runs is always registered with the `champion` alias. When a better model is found, the alias moves to the new version automatically.

---

## Accessing MLflow from other devices

The UI is served on `0.0.0.0` so anyone on the same network can access it:

```
http://<your-machine-ip>:8080
```

Find your IP with `ipconfig` (Windows) or `ifconfig` (Mac/Linux).

---

## Feature Auto-Detection

The pipeline works on any CSV — no schema configuration needed. Columns are selected automatically using these rules:

- Must be numeric (or coercible to numeric)
- Must have less than 50% missing values  
- Must not be constant (zero variance)
- Must not match identifier patterns: `id`, `index`, `timestamp`, `label`, `date`, etc.

Non-numeric columns, identifiers, and timestamps are dropped automatically.

---

## Duplicate Detection

Files are tracked by **MD5 hash**, not filename. Renaming a file that has already been processed will not trigger retraining. The hash log is saved to `processed_files.json`.

---

## Tech Stack

- **Python 3.11**
- **TensorFlow / Keras** — LSTM Autoencoder
- **MLflow** — experiment tracking and model registry
- **scikit-learn** — preprocessing and train/test split
- **pandas / numpy** — data handling

---

## License

MIT
