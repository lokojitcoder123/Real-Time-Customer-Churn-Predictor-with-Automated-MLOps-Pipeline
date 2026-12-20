"""Unit tests for data validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generate_data import generate_synthetic_churn_data
from src.data.validate import DataValidationError, validate_dataframe


@pytest.fixture
def valid_df() -> pd.DataFrame:
    return generate_synthetic_churn_data(n_rows=200, seed=42)


def test_validate_passes_on_valid_data(valid_df: pd.DataFrame) -> None:
    result = validate_dataframe(valid_df)
    assert len(result) == 200


def test_validate_catches_missing_column(valid_df: pd.DataFrame) -> None:
    bad_df = valid_df.drop(columns=["monthly_charges"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_dataframe(bad_df)


def test_validate_catches_out_of_range_values(valid_df: pd.DataFrame) -> None:
    bad_df = valid_df.copy()
    bad_df.loc[0, "days_since_last_login"] = 999
    with pytest.raises(DataValidationError, match="outside"):
        validate_dataframe(bad_df)


def test_validate_catches_duplicate_user_id(valid_df: pd.DataFrame) -> None:
    bad_df = valid_df.copy()
    bad_df.loc[1, "user_id"] = bad_df.loc[0, "user_id"]
    with pytest.raises(DataValidationError, match="duplicate 'user_id'"):
        validate_dataframe(bad_df)


def test_validate_catches_invalid_target(valid_df: pd.DataFrame) -> None:
    bad_df = valid_df.copy()
    bad_df.loc[0, "churned"] = 2
    with pytest.raises(DataValidationError, match="only 0 and 1"):
        validate_dataframe(bad_df)
