"""Feature engineering and sklearn preprocessing pipeline.

All derived-feature computation and ColumnTransformer preprocessing live inside
a single sklearn Pipeline so training and real-time API serving apply identical
transformations with zero training-serving skew.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import settings

logger = logging.getLogger(__name__)

RAW_NUMERIC_FEATURES: list[str] = [
    "tenure_days",
    "monthly_charges",
    "logins_last_7d",
    "logins_last_30d",
    "avg_session_minutes",
    "features_used_count",
    "support_tickets_30d",
    "failed_payments_90d",
    "days_since_last_login",
    "seats_count",
    "nps_score",
]

DERIVED_NUMERIC_FEATURES: list[str] = [
    "login_trend",
    "engagement_score",
    "payment_risk_flag",
    "tickets_per_tenure",
]

ALL_NUMERIC_FEATURES: list[str] = RAW_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

CATEGORICAL_FEATURES: list[str] = [
    "plan_type",
    "contract_type",
]

DROP_COLUMNS: list[str] = ["user_id", "signup_date", "churned"]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific churn features and drop non-predictive IDs/dates.

    Implements sklearn's TransformerMixin so it can be embedded directly inside
    the saved Pipeline and serialized with MLflow/joblib.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> ChurnFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Drop identifier, date, and target columns if present so they never leak into the model
        for col in DROP_COLUMNS:
            if col in df.columns:
                df = df.drop(columns=[col])

        # 1. login_trend: ratio of recent 7d logins to weekly average over last 30d
        df["login_trend"] = df["logins_last_7d"] / (df["logins_last_30d"] / 4.0 + 1.0)

        # 2. engagement_score: weighted combination of usage frequency, depth, and breadth
        # Fill missing avg_session_minutes with 0.0 temporarily for the composite score;
        # the raw avg_session_minutes column still goes through median imputation later.
        session_mins = df["avg_session_minutes"].fillna(0.0)
        df["engagement_score"] = (
            0.4 * (df["logins_last_30d"] / 30.0)
            + 0.3 * (session_mins / 60.0)
            + 0.3 * (df["features_used_count"] / 30.0)
        )

        # 3. payment_risk_flag: binary indicator for any recent failed payment
        df["payment_risk_flag"] = (df["failed_payments_90d"] >= 1).astype(int)

        # 4. tickets_per_tenure: support friction normalized by account age in months
        df["tickets_per_tenure"] = df["support_tickets_30d"] / (df["tenure_days"] / 30.0 + 1.0)

        return df[ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_feature_pipeline() -> Pipeline:
    """Return the combined feature engineering + preprocessing sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
        ]
    )


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = settings.random_state,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified 80/20 train-test split.

    Why stratified: Churn is an imbalanced target (~18-22% positive). Stratification
    preserves the exact churn class ratio in both train and hold-out splits, preventing
    evaluation variance and ensuring reliable PR-AUC / recall estimates.
    """
    X = df.drop(columns=["churned"])
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info(
        "Stratified split complete: train=%d (churn=%.2f%%), test=%d (churn=%.2f%%)",
        len(X_train),
        y_train.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def save_reference_dataset(X_train: pd.DataFrame) -> None:
    """Save training feature set to data/reference/reference.parquet for drift detection."""
    engineered = ChurnFeatureEngineer().transform(X_train)
    ref_path = settings.reference_data_path
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    engineered.to_parquet(ref_path, index=False)
    logger.info("Saved reference dataset (%d rows) to %s", len(engineered), ref_path)


def get_feature_names_from_pipeline(pipeline: Pipeline) -> list[str]:
    """Extract output feature names after ColumnTransformer (for reporting/explainability)."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return ALL_NUMERIC_FEATURES + cat_names
