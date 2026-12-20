"""Unit tests for thresholding, evaluation artifacts, preprocessing, and stream payload builder."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.generate_data import generate_synthetic_churn_data, save_raw_data
from src.data.preprocess import load_clean_dataset
from src.features.build_features import (
    ChurnFeatureEngineer,
    build_preprocessor,
    get_feature_names_from_pipeline,
    split_data,
)
from src.models.evaluate import (
    compute_classification_metrics,
    extract_feature_importances,
    save_evaluation_artifacts,
)
from src.models.threshold import find_optimal_threshold, load_threshold, save_threshold
from src.simulate_stream import build_random_payload


def test_threshold_optimization_and_persistence(tmp_path) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.7, 0.85, 0.95])
    thresh, cost = find_optimal_threshold(y_true, y_prob, cost_fn=500.0, cost_fp=50.0)
    assert 0.05 <= thresh <= 0.95
    assert cost >= 0.0

    saved_path = save_threshold(thresh, path=tmp_path / "threshold.json")
    assert load_threshold(saved_path) == thresh


def test_evaluation_metrics_and_artifacts(tmp_path) -> None:
    df = generate_synthetic_churn_data(n_rows=200, seed=42)
    X_train, X_test, y_train, y_test = split_data(df)

    pipe = Pipeline(
        steps=[
            ("feature_engineering", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]

    metrics = compute_classification_metrics(y_test.to_numpy(), probs, threshold=0.50)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    feature_names = get_feature_names_from_pipeline(pipe)
    importances = extract_feature_importances(pipe, feature_names)
    assert len(importances) == len(feature_names)

    artifacts = save_evaluation_artifacts(
        y_true=y_test.to_numpy(),
        y_prob=probs,
        threshold=0.50,
        feature_names=feature_names,
        output_dir=tmp_path,
    )
    for path in artifacts.values():
        assert path.exists()


def test_load_clean_dataset_and_stream_payload(tmp_path) -> None:
    df = generate_synthetic_churn_data(n_rows=100, seed=42)
    csv_path = save_raw_data(df, output_path=tmp_path / "sample.csv")
    loaded_df, sha = load_clean_dataset(csv_path)
    assert len(loaded_df) == 100
    assert len(sha) == 64

    rng = np.random.default_rng(42)
    normal_payload = build_random_payload(rng, 1, drift=False)
    drift_payload = build_random_payload(rng, 2, drift=True)
    assert normal_payload["user_id"] == "sim_000001"
    assert drift_payload["days_since_last_login"] >= 60
