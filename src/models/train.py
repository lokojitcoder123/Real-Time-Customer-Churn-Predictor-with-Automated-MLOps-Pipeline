"""Model training, hyperparameter tuning, and MLflow experiment tracking."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import requests
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, settings, setup_logging
from src.data.preprocess import load_clean_dataset
from src.features.build_features import (
    ChurnFeatureEngineer,
    build_preprocessor,
    get_feature_names_from_pipeline,
    save_reference_dataset,
    split_data,
)
from src.models.evaluate import (
    compute_classification_metrics,
    extract_feature_importances,
    save_evaluation_artifacts,
)
from src.models.threshold import find_optimal_threshold, save_threshold

logger = logging.getLogger(__name__)


def resolve_tracking_uri() -> str:
    """Use configured MLFLOW_TRACKING_URI if reachable, else local SQLite store."""
    uri = settings.mlflow_tracking_uri
    parsed = urlparse(uri)
    if parsed.scheme in {"http", "https"}:
        try:
            resp = requests.get(f"{uri.rstrip('/')}/health", timeout=2)
            if resp.status_code < 500:
                return uri
        except requests.RequestException:
            fallback_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
            logger.warning(
                "MLflow server at %s is unreachable; falling back to %s",
                uri,
                fallback_uri,
            )
            return fallback_uri
    return uri


def build_candidate_pipelines(random_state: int = settings.random_state) -> dict[str, Pipeline]:
    """Build candidate sklearn Pipelines with identical preprocessing and imbalance handling."""
    candidates: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    for name, clf in candidates.items():
        pipelines[name] = Pipeline(
            steps=[
                ("feature_engineering", ChurnFeatureEngineer()),
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
    return pipelines


PARAM_DISTRIBUTIONS: dict[str, dict[str, list[Any]]] = {
    "LogisticRegression": {
        "classifier__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
    },
    "RandomForestClassifier": {
        "classifier__n_estimators": [150, 250, 350],
        "classifier__max_depth": [8, 12, 16, None],
        "classifier__min_samples_leaf": [2, 5, 10],
    },
    "HistGradientBoostingClassifier": {
        "classifier__learning_rate": [0.03, 0.05, 0.1, 0.15],
        "classifier__max_iter": [100, 200, 300],
        "classifier__max_depth": [4, 6, 8, None],
        "classifier__min_samples_leaf": [10, 20, 40],
    },
}


def log_run_to_mlflow(
    run_name: str,
    model_type: str,
    pipeline: Pipeline,
    params: dict[str, Any],
    metrics: dict[str, float],
    data_sha256: str,
    X_train_sample: pd.DataFrame,
    y_test: pd.Series,
    y_test_prob: np.ndarray,
    threshold: float,
) -> str:
    """Log parameters, metrics, artifacts, data hash, and model signature to MLflow."""
    feature_names = get_feature_names_from_pipeline(pipeline)
    importances = extract_feature_importances(pipeline, feature_names)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("data_sha256", data_sha256)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("optimal_threshold", threshold)

        # Log clean model hyperparameters
        for k, v in params.items():
            mlflow.log_param(k, str(v))

        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            artifacts = save_evaluation_artifacts(
                y_true=y_test.to_numpy(),
                y_prob=y_test_prob,
                threshold=threshold,
                feature_names=feature_names,
                output_dir=tmp_path,
            )
            # Also persist feature importances as metadata JSON for API explainability
            imp_path = tmp_path / "feature_importances.json"
            imp_path.write_text(json.dumps(importances, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(imp_path))

            for art_path in artifacts.values():
                mlflow.log_artifact(str(art_path))

        input_example = X_train_sample.head(5)
        example_preds = pipeline.predict_proba(input_example)[:, 1]
        signature = infer_signature(input_example, example_preds)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )
        return run.info.run_id


def run_training(data_path: Path | None = None) -> dict[str, Any]:
    """Execute full training, CV, tuning, thresholding, and MLflow logging."""
    df, data_sha256 = load_clean_dataset(data_path)
    X_train, X_test, y_train, y_test = split_data(df)
    save_reference_dataset(X_train)

    tracking_uri = resolve_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.random_state)
    pipelines = build_candidate_pipelines()

    comparison_rows: list[dict[str, Any]] = []
    best_cv_pr_auc = -1.0
    best_model_name = ""

    # Stage 4a: 5-fold CV across all candidates
    for name, pipe in pipelines.items():
        logger.info("Running 5-fold StratifiedKFold CV for %s...", name)
        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=-1,
        )
        cv_roc = float(np.mean(cv_results["test_roc_auc"]))
        cv_pr = float(np.mean(cv_results["test_pr_auc"]))

        pipe.fit(X_train, y_train)
        y_test_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test.to_numpy(), y_test_prob, threshold=0.50)

        run_metrics = {
            "cv_roc_auc": cv_roc,
            "cv_pr_auc": cv_pr,
            **test_metrics,
        }
        log_run_to_mlflow(
            run_name=f"baseline_{name}",
            model_type=name,
            pipeline=pipe,
            params=pipe.named_steps["classifier"].get_params(),
            metrics=run_metrics,
            data_sha256=data_sha256,
            X_train_sample=X_train,
            y_test=y_test,
            y_test_prob=y_test_prob,
            threshold=0.50,
        )

        comparison_rows.append({"model": name, "stage": "baseline", **run_metrics})
        logger.info(
            "%s -> CV PR-AUC=%.4f, CV ROC-AUC=%.4f, Test ROC-AUC=%.4f, Test Recall=%.4f",
            name,
            cv_pr,
            cv_roc,
            test_metrics["roc_auc"],
            test_metrics["recall"],
        )
        if cv_pr > best_cv_pr_auc:
            best_cv_pr_auc = cv_pr
            best_model_name = name

    # Stage 4b: Tune best candidate with RandomizedSearchCV
    logger.info("Tuning best candidate (%s) with RandomizedSearchCV...", best_model_name)
    base_pipe = build_candidate_pipelines()[best_model_name]
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=PARAM_DISTRIBUTIONS[best_model_name],
        n_iter=8,
        scoring="average_precision",
        cv=cv,
        random_state=settings.random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_pipeline: Pipeline = search.best_estimator_

    # Stage 7: Optimize decision threshold on out-of-fold validation probabilities (no test leakage)
    oof_probs = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    optimal_threshold, min_cost = find_optimal_threshold(y_train.to_numpy(), oof_probs)
    save_threshold(optimal_threshold)

    y_test_prob_best = best_pipeline.predict_proba(X_test)[:, 1]
    best_test_metrics = compute_classification_metrics(
        y_test.to_numpy(), y_test_prob_best, threshold=optimal_threshold
    )
    best_metrics = {
        "cv_pr_auc": float(search.best_score_),
        "optimal_threshold": optimal_threshold,
        "expected_cost": min_cost,
        **best_test_metrics,
    }

    best_run_id = log_run_to_mlflow(
        run_name=f"tuned_{best_model_name}",
        model_type=best_model_name,
        pipeline=best_pipeline,
        params=search.best_params_,
        metrics=best_metrics,
        data_sha256=data_sha256,
        X_train_sample=X_train,
        y_test=y_test,
        y_test_prob=y_test_prob_best,
        threshold=optimal_threshold,
    )

    comparison_rows.append({"model": best_model_name, "stage": "tuned", **best_metrics})
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = settings.reports_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Saved model comparison table to %s", comparison_path)

    # Save local fallback pipeline copy for API resilience if MLflow is unreachable
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, settings.fallback_model_path)
    logger.info("Saved local fallback pipeline to %s", settings.fallback_model_path)

    return {
        "best_run_id": best_run_id,
        "best_model_name": best_model_name,
        "metrics": best_metrics,
        "threshold": optimal_threshold,
        "tracking_uri": tracking_uri,
    }


if __name__ == "__main__":
    setup_logging()
    result = run_training()
    logger.info("Training complete: %s", result)
