
import os
import mlflow

def setup_tracking():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI is not configured")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ticket-router")

    print("MLflow tracking configured successfully!")
    print("Experiment: ticket-router")
    print("Tracking URI:", tracking_uri)
