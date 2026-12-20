"""Data validation gate for raw churn datasets.

Stops the pipeline with a clear, descriptive DataValidationError if schema,
value ranges, uniqueness, target encoding, or missingness thresholds fail.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import EXTERNAL_COLUMN_MAPPING, settings, setup_logging

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when input data violates schema or quality contracts."""


REQUIRED_COLUMNS: dict[str, str] = {
    "user_id": "string",
    "signup_date": "string",
    "plan_type": "category",
    "contract_type": "category",
    "tenure_days": "int",
    "monthly_charges": "float",
    "logins_last_7d": "int",
    "logins_last_30d": "int",
    "avg_session_minutes": "float",
    "features_used_count": "int",
    "support_tickets_30d": "int",
    "failed_payments_90d": "int",
    "days_since_last_login": "int",
    "seats_count": "int",
    "nps_score": "float",
    "churned": "int",
}

NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "tenure_days": (1, 1500),
    "monthly_charges": (0, 500),
    "logins_last_7d": (0, 50),
    "logins_last_30d": (0, 200),
    "avg_session_minutes": (0, 240),
    "features_used_count": (0, 30),
    "support_tickets_30d": (0, 20),
    "failed_payments_90d": (0, 6),
    "days_since_last_login": (0, 120),
    "seats_count": (1, 500),
    "nps_score": (0, 10),
}

ALLOWED_CATEGORIES: dict[str, set[str]] = {
    "plan_type": {"free", "basic", "pro", "enterprise"},
    "contract_type": {"monthly", "annual"},
}

MAX_MISSING_SHARE = 0.10


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate dataframe schema, ranges, uniqueness, and missingness.

    Raises DataValidationError on the first set of violations found.
    """
    if df.empty:
        raise DataValidationError("Input dataframe is empty.")

    expected_cols = set(REQUIRED_COLUMNS.keys())
    if not require_target:
        expected_cols.discard("churned")

    missing_cols = sorted(expected_cols - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    # Check duplicate user_id
    if df["user_id"].isna().any():
        raise DataValidationError("Column 'user_id' contains null values.")
    if df["user_id"].duplicated().any():
        dup_count = int(df["user_id"].duplicated().sum())
        raise DataValidationError(f"Found {dup_count} duplicate 'user_id' values.")

    # Check missing value share (< 10% per column)
    for col in expected_cols:
        missing_share = float(df[col].isna().mean())
        if missing_share >= MAX_MISSING_SHARE:
            raise DataValidationError(
                f"Column '{col}' missing share {missing_share:.2%} exceeds limit {MAX_MISSING_SHARE:.0%}."
            )

    # Check numeric types and value ranges
    for col, (min_val, max_val) in NUMERIC_RANGES.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(
                f"Column '{col}' must be numeric, got {df[col].dtype}."
            )
        non_null = df[col].dropna()
        if ((non_null < min_val) | (non_null > max_val)).any():
            bad_min = non_null.min()
            bad_max = non_null.max()
            raise DataValidationError(
                f"Column '{col}' has values outside [{min_val}, {max_val}] (observed [{bad_min}, {bad_max}])."
            )

    # Check categorical values
    for col, allowed in ALLOWED_CATEGORIES.items():
        observed = set(df[col].dropna().astype(str).unique())
        invalid = observed - allowed
        if invalid:
            raise DataValidationError(
                f"Column '{col}' contains invalid categories: {sorted(invalid)}. Allowed: {sorted(allowed)}."
            )

    # Check target values (0 and 1 only)
    if require_target:
        if df["churned"].isna().any():
            raise DataValidationError("Target column 'churned' contains null values.")
        unique_targets = set(df["churned"].unique())
        if not unique_targets.issubset({0, 1}):
            raise DataValidationError(
                f"Target column 'churned' must contain only 0 and 1, got {sorted(unique_targets)}."
            )

    logger.info("Data validation passed for %d rows and %d columns.", len(df), len(df.columns))
    return df


def load_and_validate(path: Path | None = None, require_target: bool = True) -> pd.DataFrame:
    """Load CSV from path (applying external column mapping if needed) and validate."""
    data_path = path or settings.raw_data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Raw data file not found at {data_path}")

    df = pd.read_csv(data_path)
    # Map external column names if present (e.g., Telco Customer Churn CSV)
    rename_map = {k: v for k, v in EXTERNAL_COLUMN_MAPPING.items() if k in df.columns}
    if rename_map:
        logger.info("Applying external column mapping: %s", rename_map)
        df = df.rename(columns=rename_map)

    return validate_dataframe(df, require_target=require_target)


if __name__ == "__main__":
    setup_logging()
    load_and_validate()
