"""Register a trained MLflow run into the Model Registry as 'challenger'."""

from __future__ import annotations

import logging

import mlflow
from mlflow.tracking import MlflowClient

from src.config import settings, setup_logging
from src.models.train import resolve_tracking_uri

logger = logging.getLogger(__name__)


def register_challenger(run_id: str, model_name: str = settings.model_name) -> str:
    """Register the model from run_id and assign the 'challenger' alias."""
    tracking_uri = resolve_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = str(mv.version)

    try:
        client.set_registered_model_alias(
            name=model_name,
            alias=settings.challenger_alias,
            version=version,
        )
        logger.info(
            "Registered %s version %s with alias '%s'",
            model_name,
            version,
            settings.challenger_alias,
        )
    except Exception as exc:  # Fallback if older registry backend lacks alias support
        logger.warning("Alias assignment failed (%s); transitioning to Staging stage.", exc)
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Staging",
        )

    return version


if __name__ == "__main__":
    setup_logging()
    mlflow.set_tracking_uri(resolve_tracking_uri())
    exp = mlflow.get_experiment_by_name(settings.mlflow_experiment_name)
    if exp is None:
        raise RuntimeError(f"Experiment '{settings.mlflow_experiment_name}' not found.")
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.pr_auc DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("No MLflow runs found to register.")
    top_run_id = str(runs.iloc[0]["run_id"])
    register_challenger(top_run_id)
