"""Unit tests for feature engineering and preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from src.data.generate_data import generate_synthetic_churn_data
from src.features.build_features import (
    ALL_NUMERIC_FEATURES,
    ChurnFeatureEngineer,
    build_feature_pipeline,
)


def test_feature_engineering_creates_derived_columns_and_drops_ids() -> None:
    df = generate_synthetic_churn_data(n_rows=100, seed=42)
    engineer = ChurnFeatureEngineer()
    transformed = engineer.transform(df)

    assert "user_id" not in transformed.columns
    assert "signup_date" not in transformed.columns
    assert "churned" not in transformed.columns
    for col in ALL_NUMERIC_FEATURES:
        assert col in transformed.columns


def test_full_preprocessing_pipeline_has_no_nans() -> None:
    df = generate_synthetic_churn_data(n_rows=300, seed=42)
    X = df.drop(columns=["churned"])
    pipeline = build_feature_pipeline()
    out = pipeline.fit_transform(X)

    assert not np.isnan(out).any()
    # 15 numeric features + 4 plan_type + 2 contract_type = 21 columns
    assert out.shape == (300, 21)
