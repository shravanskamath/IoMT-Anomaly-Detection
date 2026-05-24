import os
import socket
import mlflow
from mlflow.tracking import MlflowClient
from config import MLFLOW_DIR, MLFLOW_TRACKING_URI

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def get_local_ip():
    """Get the machine's local network IP (not 127.0.0.1)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def get_best_run(experiment_name="IoT_Anomaly_Detection"):
    """Find the run with the lowest reconstruction mean across all runs."""
    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        print(f"[ERROR] Experiment '{experiment_name}' not found in MLflow.")
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_reconstruction_mean ASC"],
        max_results=1
    )

    if not runs:
        print("[ERROR] No runs found in MLflow yet.")
        return None

    return runs[0]


def clear_champion_alias(client, model_name, new_version):
    """Remove 'champion' alias from all versions except the new one."""
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        for v in versions:
            if "champion" in (v.aliases or []) and v.version != new_version:
                client.delete_registered_model_alias(
                    name=model_name,
                    alias="champion"
                )
                print(f"  Removed 'champion' alias from version {v.version}")
    except Exception:
        pass


def register_best_model():
    """Find best run, show its details, and register it under the dataset name."""
    client = MlflowClient()

    print("\n  Searching for best model across all MLflow runs...")
    best_run = get_best_run()

    if not best_run:
        return

    run_id  = best_run.info.run_id
    metrics = best_run.data.metrics
    params  = best_run.data.params

    source_file = params.get("source_file", "unknown.csv")
    model_name  = source_file.replace(".csv", "").replace(" ", "_")

    print("\n" + "=" * 55)
    print("  Best Performing Model Found")
    print("=" * 55)
    print(f"  Run ID      : {run_id}")
    print(f"  Source file : {source_file}")
    print(f"  Model name  : {model_name}")
    print(f"  Epochs      : {params.get('epochs', 'N/A')}")
    print(f"  Latent dim  : {params.get('latent_dim', 'N/A')}")
    print()
    print("  Metrics:")
    print(f"    Reconstruction mean : {metrics.get('test_reconstruction_mean', 0):.6f}")
    print(f"    Reconstruction std  : {metrics.get('test_reconstruction_std',  0):.6f}")
    print(f"    Anomaly threshold   : {metrics.get('anomaly_threshold',        0):.6f}")
    print(f"    Anomalies detected  : {metrics.get('anomalies_detected',       0)}")
    print(f"    Anomaly rate (%)    : {metrics.get('anomaly_rate_pct',         0)}")
    print("=" * 55)

    model_uri = f"runs:/{run_id}/autoencoder"
    print(f"\n  Registering as '{model_name}'...")

    result  = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = result.version

    client.update_model_version(
        name=model_name,
        version=version,
        description=(
            f"Best model from {source_file}. "
            f"Run: {run_id}. "
            f"Reconstruction mean: {metrics.get('test_reconstruction_mean', 0):.6f}. "
            f"Anomaly rate: {metrics.get('anomaly_rate_pct', 0)}%."
        )
    )

    # Remove 'champion' from any older version before setting it on the new one
    clear_champion_alias(client, model_name, version)

    try:
        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=version
        )
        print(f"  Alias 'champion' → version {version}")
    except Exception:
        pass

    local_ip = get_local_ip()

    print("\n" + "=" * 55)
    print("  Model Registered Successfully!")
    print(f"  Name    : {model_name}")
    print(f"  Version : {version}")
    print(f"  URI     : {model_uri}")
    print("=" * 55)
    print(f"  View at: http://{local_ip}:8080/#/models")
    print("=" * 55)
