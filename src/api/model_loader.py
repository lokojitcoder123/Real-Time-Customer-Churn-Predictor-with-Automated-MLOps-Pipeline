"""Model loader with MLflow Registry primary load and local joblib fallback."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from src.config import settings
from src.features.build_features import get_feature_names_from_pipeline
from src.models.evaluate import extract_feature_importances
from src.models.threshold import load_threshold
from src.monitoring.metrics import MODEL_INFO_GAUGE

logger = logging.getLogger(__name__)

# Features where higher values typically lower churn risk (used for directional sign when tree importances are unsigned)
PROTECTIVE_FEATURES: set[str] = {
    "tenure_days",
    "logins_last_7d",
    "logins_last_30d",
    "avg_session_minutes",
    "features_used_count",
    "nps_score",
    "engagement_score",
    "login_trend",
}


class ModelManager:
    """Thread-safe holder for the active sklearn Pipeline and its metadata."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pipeline: Any | None = None
        self.model_name: str = settings.model_name
        self.model_version: str = "unloaded"
        self.alias: str = settings.model_alias
        self.metrics: dict[str, float] = {}
        self.threshold: float = load_threshold()
        self.trained_at: str | None = None
        self.feature_names: list[str] = []
        self.global_importances: dict[str, float] = {}

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def load(self) -> None:
        """Load champion model from MLflow Registry, falling back to local joblib."""
        with self._lock:
            loaded = self._try_load_from_mlflow()
            if not loaded:
                self._load_from_fallback()

            if self.pipeline is not None:
                try:
                    self.feature_names = get_feature_names_from_pipeline(self.pipeline)
                    self.global_importances = extract_feature_importances(
                        self.pipeline, self.feature_names
                    )
                except Exception as exc:
                    logger.warning("Could not extract feature importances: %s", exc)
                    self.feature_names = []
                    self.global_importances = {}

                MODEL_INFO_GAUGE.labels(version=self.model_version).set(1)

    def _try_load_from_mlflow(self) -> bool:
        try:
            if settings.mlflow_tracking_uri.startswith("http"):
                requests.get(f"{settings.mlflow_tracking_uri.rstrip('/')}/health", timeout=2)
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
            mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
            model_uri = f"models:/{settings.model_name}@{settings.model_alias}"
            pipeline = mlflow.sklearn.load_model(model_uri)
            run = client.get_run(mv.run_id)

            self.pipeline = pipeline
            self.model_version = str(mv.version)
            self.alias = settings.model_alias
            self.metrics = {k: round(float(v), 4) for k, v in run.data.metrics.items()}
            self.threshold = float(
                run.data.params.get("optimal_threshold", load_threshold())
            )
            ts_ms = run.info.start_time
            self.trained_at = (
                datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()
                if ts_ms
                else None
            )
            logger.info(
                "Loaded model '%s@%s' (version=%s, threshold=%.4f) from MLflow",
                self.model_name,
                self.alias,
                self.model_version,
                self.threshold,
            )
            return True
        except Exception as exc:
            logger.warning("MLflow model load failed (%s); trying local fallback.", exc)
            return False

    def _load_from_fallback(self) -> None:
        if settings.fallback_model_path.exists():
            self.pipeline = joblib.load(settings.fallback_model_path)
            self.model_version = "local-fallback"
            self.alias = "local"
            self.threshold = load_threshold()
            self.trained_at = datetime.fromtimestamp(
                settings.fallback_model_path.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            logger.info(
                "Loaded fallback model from %s (threshold=%.4f)",
                settings.fallback_model_path,
                self.threshold,
            )
        else:
            logger.error("No model available in MLflow or at %s", settings.fallback_model_path)
            self.pipeline = None

    def predict_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run inference and compute risk tier and top contributing factors."""
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded.")

        df = pd.DataFrame(payloads)
        probs = self.pipeline.predict_proba(df)[:, 1]

        # Transform features once for weighted local attribution
        transformed = None
        if self.feature_names and self.global_importances:
            try:
                engineered = self.pipeline.named_steps["feature_engineering"].transform(df)
                transformed = self.pipeline.named_steps["preprocessor"].transform(engineered)
            except Exception:
                transformed = None

        results: list[dict[str, Any]] = []
        for idx, prob in enumerate(probs):
            p = float(np.clip(prob, 0.0, 1.0))
            label = 1 if p >= self.threshold else 0
            if p < settings.risk_low:
                tier = "low"
            elif p <= settings.risk_high:
                tier = "medium"
            else:
                tier = "high"

            top_factors = self._compute_top_factors(
                transformed[idx] if transformed is not None else None
            )

            results.append(
                {
                    "user_id": payloads[idx]["user_id"],
                    "churn_probability": round(p, 4),
                    "churn_label": label,
                    "risk_tier": tier,
                    "model_version": self.model_version,
                    "top_factors": top_factors,
                }
            )
        return results

    def _compute_top_factors(
        self, scaled_row: np.ndarray | None, top_k: int = 3
    ) -> list[dict[str, str]]:
        """Rank top_k features by |importance * standardized_value|."""
        if scaled_row is None or not self.global_importances:
            return [
                {"feature": "days_since_last_login", "direction": "increases_risk"},
                {"feature": "failed_payments_90d", "direction": "increases_risk"},
                {"feature": "logins_last_7d", "direction": "decreases_risk"},
            ]

        scored: list[tuple[float, str, str]] = []
        for i, feat in enumerate(self.feature_names):
            if i >= len(scaled_row):
                break
            imp = self.global_importances.get(feat, 0.0)
            val = float(scaled_row[i])
            magnitude = abs(imp * max(abs(val), 0.25))

            if feat in PROTECTIVE_FEATURES:
                direction = "decreases_risk" if val >= 0 else "increases_risk"
            else:
                direction = "increases_risk" if val >= 0 else "decreases_risk"

            scored.append((magnitude, feat, direction))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"feature": feat, "direction": direction} for _, feat, direction in scored[:top_k]]
