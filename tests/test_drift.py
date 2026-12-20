"""Unit tests for PSI and KS drift detection."""

from __future__ import annotations

import numpy as np

from src.data.generate_data import generate_synthetic_churn_data
from src.features.build_features import ChurnFeatureEngineer
from src.monitoring.drift import DriftDetector, calculate_psi


def test_identical_distributions_have_near_zero_psi() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, size=2000)
    psi = calculate_psi(ref, ref.copy())
    assert psi < 0.01


def test_shifted_distribution_has_high_psi() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, size=2000)
    shifted = rng.normal(2.5, 1, size=2000)
    psi = calculate_psi(ref, shifted)
    assert psi > 0.20


def test_drift_detector_flags_retraining_on_shifted_batch(tmp_path) -> None:
    df = generate_synthetic_churn_data(n_rows=500, seed=42)
    engineer = ChurnFeatureEngineer()
    ref_df = engineer.transform(df.drop(columns=["churned"]))
    ref_path = tmp_path / "reference.parquet"
    ref_df.to_parquet(ref_path, index=False)

    detector = DriftDetector(reference_path=ref_path, window_size=200, min_samples_for_check=50)

    # Shift multiple features dramatically
    shifted_df = ref_df.copy()
    shifted_df["days_since_last_login"] = 115
    shifted_df["failed_payments_90d"] = 5
    shifted_df["support_tickets_30d"] = 18
    shifted_df["monthly_charges"] = 480.0

    report = detector.evaluate_drift(ref_df, shifted_df)
    assert report.retraining_needed is True
    assert len(report.drifted_features) >= 3
