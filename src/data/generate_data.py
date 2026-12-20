"""Synthetic SaaS customer churn dataset generator.

Generates 20,000 realistic subscription user records with controlled class
imbalance (15-25% churn), realistic feature correlations, Gaussian noise for
class overlap, and ~3% missingness in `nps_score` and `avg_session_minutes`.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings, setup_logging

logger = logging.getLogger(__name__)


def generate_synthetic_churn_data(
    n_rows: int = 20_000,
    seed: int = settings.random_state,
) -> pd.DataFrame:
    """Generate synthetic SaaS user data with realistic churn dynamics."""
    rng = np.random.default_rng(seed)
    reference_date = date(2026, 12, 1)

    user_ids = [f"u_{i:05d}" for i in range(1, n_rows + 1)]

    plan_types = rng.choice(
        ["free", "basic", "pro", "enterprise"],
        size=n_rows,
        p=[0.25, 0.35, 0.28, 0.12],
    )
    contract_types = rng.choice(
        ["monthly", "annual"],
        size=n_rows,
        p=[0.65, 0.35],
    )

    tenure_days = rng.integers(1, 1501, size=n_rows)
    signup_dates = [
        (reference_date - timedelta(days=int(t))).isoformat() for t in tenure_days
    ]

    # Monthly charges correlate with plan_type
    base_charges = np.select(
        [
            plan_types == "free",
            plan_types == "basic",
            plan_types == "pro",
            plan_types == "enterprise",
        ],
        [0.0, 29.0, 79.0, 249.0],
        default=49.0,
    )
    seats_count = np.where(
        plan_types == "enterprise",
        rng.integers(10, 501, size=n_rows),
        np.where(
            plan_types == "pro",
            rng.integers(2, 50, size=n_rows),
            rng.integers(1, 10, size=n_rows),
        ),
    )
    monthly_charges = np.clip(
        base_charges + (seats_count * 0.5) + rng.normal(0, 10, size=n_rows),
        0.0,
        500.0,
    ).round(2)
    monthly_charges = np.where(plan_types == "free", 0.0, monthly_charges)

    # Engagement & risk behavioral features
    days_since_last_login = rng.integers(0, 121, size=n_rows)
    # Users who logged in recently tend to have more logins in 7d/30d
    activity_factor = np.clip(1.0 - (days_since_last_login / 120.0), 0.05, 1.0)
    logins_last_30d = np.clip(
        (rng.poisson(28, size=n_rows) * activity_factor).astype(int), 0, 200
    )
    logins_last_7d = np.clip(
        rng.binomial(n=np.maximum(logins_last_30d, 1), p=0.28), 0, 50
    )
    avg_session_minutes = np.clip(
        rng.gamma(shape=3.0, scale=12.0, size=n_rows) * (0.5 + 0.5 * activity_factor),
        0.0,
        240.0,
    ).round(2)
    features_used_count = np.clip(
        (rng.integers(1, 25, size=n_rows) * (0.4 + 0.6 * activity_factor)).astype(int),
        0,
        30,
    )

    support_tickets_30d = np.clip(rng.poisson(1.4, size=n_rows), 0, 20)
    failed_payments_90d = np.clip(
        rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_rows, p=[0.74, 0.14, 0.06, 0.03, 0.015, 0.01, 0.005]),
        0,
        6,
    )
    nps_score = np.clip(
        np.round(7.0 - 0.5 * support_tickets_30d - 0.6 * failed_payments_90d + rng.normal(0, 2.0, size=n_rows)),
        0,
        10,
    ).astype(float)

    # Compute latent churn log-odds with clear signal + Gaussian noise for realistic overlap.
    # Calibrated to yield ~18-22% churn rate and strong separability (ROC-AUC >= 0.85).
    is_monthly = (contract_types == "monthly").astype(float)
    logit = (
        -3.15
        + 0.038 * days_since_last_login
        + 0.95 * failed_payments_90d
        + 0.32 * support_tickets_30d
        + 1.05 * is_monthly
        - 0.065 * logins_last_7d
        - 0.025 * logins_last_30d
        - 0.095 * features_used_count
        - 0.0014 * tenure_days
        - 0.10 * nps_score
        + rng.normal(0.0, 0.75, size=n_rows)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = rng.binomial(1, churn_prob, size=n_rows)

    # Inject ~3% missing values into nps_score and avg_session_minutes
    missing_nps_mask = rng.random(n_rows) < 0.03
    missing_session_mask = rng.random(n_rows) < 0.03
    nps_score[missing_nps_mask] = np.nan
    avg_session_minutes_arr = avg_session_minutes.astype(float)
    avg_session_minutes_arr[missing_session_mask] = np.nan

    df = pd.DataFrame(
        {
            "user_id": user_ids,
            "signup_date": signup_dates,
            "plan_type": plan_types,
            "contract_type": contract_types,
            "tenure_days": tenure_days.astype(int),
            "monthly_charges": monthly_charges.astype(float),
            "logins_last_7d": logins_last_7d.astype(int),
            "logins_last_30d": logins_last_30d.astype(int),
            "avg_session_minutes": avg_session_minutes_arr,
            "features_used_count": features_used_count.astype(int),
            "support_tickets_30d": support_tickets_30d.astype(int),
            "failed_payments_90d": failed_payments_90d.astype(int),
            "days_since_last_login": days_since_last_login.astype(int),
            "seats_count": seats_count.astype(int),
            "nps_score": nps_score,
            "churned": churned.astype(int),
        }
    )

    churn_rate = df["churned"].mean() * 100
    logger.info(
        "Generated %d synthetic rows (churn rate: %.2f%%, missing nps: %.2f%%, missing session: %.2f%%)",
        len(df),
        churn_rate,
        df["nps_score"].isna().mean() * 100,
        df["avg_session_minutes"].isna().mean() * 100,
    )
    return df


def save_raw_data(df: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Save generated dataset to data/raw/churn_data.csv."""
    target_path = output_path or (settings.data_raw_dir / "churn_data.csv")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False)
    logger.info("Saved raw dataset to %s", target_path)
    return target_path


if __name__ == "__main__":
    setup_logging()
    dataframe = generate_synthetic_churn_data()
    save_raw_data(dataframe)
