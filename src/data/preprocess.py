"""Data preprocessing helpers including SHA-256 data versioning."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from src.config import settings
from src.data.validate import load_and_validate

logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for MLflow data lineage tracking."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_clean_dataset(path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Load, validate, and return the dataset along with its SHA-256 hash."""
    target_path = path or settings.raw_data_path
    df = load_and_validate(target_path, require_target=True)
    data_hash = compute_file_sha256(target_path)
    logger.info("Loaded validated dataset (%d rows, sha256=%s...)", len(df), data_hash[:12])
    return df, data_hash
