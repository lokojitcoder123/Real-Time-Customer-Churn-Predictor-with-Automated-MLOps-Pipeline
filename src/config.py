"""Central configuration module loaded from environment variables / .env."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root resolved via pathlib so all paths work identically across OSes and containers.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # MLflow & Registry
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "churn-prediction"
    model_name: str = "churn-predictor"
    model_alias: str = "champion"
    challenger_alias: str = "challenger"

    # API Security & Serving
    admin_api_key: str = "dev-admin-secret-key-12345"
    api_url: str = "http://localhost:8000"
    log_level: str = "INFO"

    # Risk Tiers
    risk_low: float = 0.30
    risk_high: float = 0.60

    # Decision Threshold Cost Matrix
    cost_false_negative: float = 500.0
    cost_false_positive: float = 50.0

    # Promotion Rules
    min_improvement: float = 0.005
    min_recall: float = 0.70

    # Drift Detection
    drift_window_size: int = 1000
    psi_threshold: float = 0.20

    # Reproducibility
    random_state: int = 42

    # Paths
    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_reference_dir: Path = PROJECT_ROOT / "data" / "reference"
    reports_dir: Path = PROJECT_ROOT / "reports"
    models_dir: Path = PROJECT_ROOT / "models"

    @property
    def raw_data_path(self) -> Path:
        """Return the first CSV in data/raw/ if present, else the default synthetic CSV path."""
        if self.data_raw_dir.exists():
            csvs = sorted(self.data_raw_dir.glob("*.csv"))
            if csvs:
                return csvs[0]
        return self.data_raw_dir / "churn_data.csv"

    @property
    def reference_data_path(self) -> Path:
        return self.data_reference_dir / "reference.parquet"

    @property
    def fallback_model_path(self) -> Path:
        return self.models_dir / "champion_pipeline.joblib"

    @property
    def threshold_config_path(self) -> Path:
        return self.models_dir / "threshold.json"


# Optional column mapping if a user drops an external CSV (e.g., Telco Customer Churn) into data/raw/
EXTERNAL_COLUMN_MAPPING: dict[str, str] = {
    "customerID": "user_id",
    "tenure": "tenure_days",
    "MonthlyCharges": "monthly_charges",
    "Contract": "contract_type",
    "Churn": "churned",
}


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure root logger once with a clean timestamped format."""
    log_level = getattr(logging, (level or settings.log_level).upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    return logging.getLogger("churn_mlops")


settings = Settings()
