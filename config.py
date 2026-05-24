import os

# Path to the folder where MLflow stores runs and artifacts
MLFLOW_DIR = r"C:\Users\hp\Desktop\mlruns.artifacts"

# MLflow tracking URI derived from the path above
MLFLOW_TRACKING_URI = "file:///" + MLFLOW_DIR.replace(os.sep, "/")

# Artifacts subdirectory
ARTIFACT_DIR = os.path.join(MLFLOW_DIR, "artifacts")

# Auto-create folders if they don't exist yet
os.makedirs(MLFLOW_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
