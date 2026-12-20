"""Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) drift detector."""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import settings
from src.features.build_features import ALL_NUMERIC_FEATURES, ChurnFeatureEngineer
from src.monitoring.metrics import FEATURE_KS_PVALUE_GAUGE, FEATURE_PSI_GAUGE

logger = logging.getLogger(__name__)


def calculate_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays.

    PSI < 0.10  -> no significant drift
    0.10 - 0.20 -> moderate drift
    > 0.20      -> significant drift
    """
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Quantile-based bin edges from reference distribution
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.unique(np.percentile(ref, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    # Extend outer edges to capture out-of-range production values
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cur_pct = np.clip(cur_counts / len(cur), eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


@dataclass
class DriftReport:
    """Summary of feature-level drift metrics and retraining flag."""

    psi_by_feature: dict[str, float]
    ks_pvalue_by_feature: dict[str, float]
    drifted_features: list[str]
    retraining_needed: bool


class DriftDetector:
    """Maintains a rolling window of recent inference features and compares against reference."""

    def __init__(
        self,
        reference_path: Path | None = None,
        window_size: int = settings.drift_window_size,
        psi_threshold: float = settings.psi_threshold,
        min_samples_for_check: int = 50,
    ) -> None:
        self.reference_path = reference_path or settings.reference_data_path
        self.window_size = window_size
        self.psi_threshold = psi_threshold
        self.min_samples_for_check = min_samples_for_check
        self._window: deque[dict[str, float]] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._engineer = ChurnFeatureEngineer()
        self._reference_df: pd.DataFrame | None = None
        self._load_reference()

    def _load_reference(self) -> None:
        if self.reference_path.exists():
            self._reference_df = pd.read_parquet(self.reference_path)
            logger.info(
                "Loaded drift reference dataset (%d rows) from %s",
                len(self._reference_df),
                self.reference_path,
            )
        else:
            logger.warning("Reference dataset not found at %s; drift checks disabled.", self.reference_path)

    def reload_reference(self) -> None:
        with self._lock:
            self._load_reference()

    def record_requests(self, payloads: list[dict]) -> DriftReport | None:
        """Append incoming user payloads to rolling window and evaluate drift when ready."""
        if not payloads:
            return None

        raw_df = pd.DataFrame(payloads)
        engineered = self._engineer.transform(raw_df)

        with self._lock:
            for row in engineered[ALL_NUMERIC_FEATURES].to_dict(orient="records"):
                self._window.append(row)

            if self._reference_df is None or len(self._window) < self.min_samples_for_check:
                return None

            current_df = pd.DataFrame(list(self._window))
            return self.evaluate_drift(self._reference_df, current_df)

    def evaluate_drift(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> DriftReport:
        """Compute PSI & KS p-value per numeric feature and update Prometheus gauges."""
        psi_scores: dict[str, float] = {}
        ks_pvalues: dict[str, float] = {}
        drifted_features: list[str] = []

        for col in ALL_NUMERIC_FEATURES:
            if col not in reference_df.columns or col not in current_df.columns:
                continue
            ref_vals = reference_df[col].to_numpy(dtype=float)
            cur_vals = current_df[col].to_numpy(dtype=float)

            psi = calculate_psi(ref_vals, cur_vals)
            ref_clean = ref_vals[~np.isnan(ref_vals)]
            cur_clean = cur_vals[~np.isnan(cur_vals)]
            ks_p = float(ks_2samp(ref_clean, cur_clean).pvalue) if len(ref_clean) > 0 and len(cur_clean) > 0 else 1.0

            psi_scores[col] = round(psi, 4)
            ks_pvalues[col] = round(ks_p, 6)

            FEATURE_PSI_GAUGE.labels(feature=col).set(psi)
            FEATURE_KS_PVALUE_GAUGE.labels(feature=col).set(ks_p)

            if psi > self.psi_threshold:
                drifted_features.append(col)

        retraining_needed = len(drifted_features) >= 3
        if retraining_needed:
            logger.warning(
                "SIGNIFICANT DATA DRIFT DETECTED in %d features (%s); retraining flagged!",
                len(drifted_features),
                ", ".join(drifted_features),
            )
        elif drifted_features:
            logger.warning("Moderate/localized drift detected in: %s", ", ".join(drifted_features))

        return DriftReport(
            psi_by_feature=psi_scores,
            ks_pvalue_by_feature=ks_pvalues,
            drifted_features=drifted_features,
            retraining_needed=retraining_needed,
        )
