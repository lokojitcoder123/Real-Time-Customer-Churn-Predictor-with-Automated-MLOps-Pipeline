"""Cost-sensitive decision threshold optimization.

Instead of defaulting to 0.50, we sweep thresholds on out-of-fold or validation
probabilities and pick the cutoff that minimizes business expected cost:
    expected_cost = COST_FALSE_NEGATIVE * FN + COST_FALSE_POSITIVE * FP
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from src.config import settings

logger = logging.getLogger(__name__)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = settings.cost_false_negative,
    cost_fp: float = settings.cost_false_positive,
) -> tuple[float, float]:
    """Find probability threshold minimizing expected business cost.

    Returns:
        (best_threshold, min_expected_cost)
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.50
    min_cost = float("inf")

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = (cost_fn * fn) + (cost_fp * fp)
        if cost < min_cost:
            min_cost = float(cost)
            best_threshold = float(round(float(thresh), 4))

    logger.info(
        "Optimal threshold=%.4f minimizes expected cost=%.2f (FN_cost=%.1f, FP_cost=%.1f)",
        best_threshold,
        min_cost,
        cost_fn,
        cost_fp,
    )
    return best_threshold, min_cost


def save_threshold(threshold: float, path: Path | None = None) -> Path:
    """Persist optimal threshold to JSON so the API fallback also uses it."""
    target = path or settings.threshold_config_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"threshold": threshold}, indent=2), encoding="utf-8")
    return target


def load_threshold(path: Path | None = None, default: float = 0.50) -> float:
    """Load persisted threshold from JSON, falling back to default."""
    target = path or settings.threshold_config_path
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
        return float(data.get("threshold", default))
    return default
