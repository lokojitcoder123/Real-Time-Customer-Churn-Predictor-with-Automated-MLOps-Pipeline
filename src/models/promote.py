"""Conditional model promotion from 'challenger' to 'champion'."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
from mlflow.tracking import MlflowClient

from src.config import settings, setup_logging
from src.models.train import resolve_tracking_uri

logger = logging.getLogger(__name__)


@dataclass
class PromotionDecision:
    """Result of evaluating a challenger model against the current champion."""

    promoted: bool
    challenger_version: str
    champion_version: str | None
    reason: str


def evaluate_promotion(
    challenger_pr_auc: float,
    challenger_recall: float,
    champion_pr_auc: float | None,
    min_improvement: float = settings.min_improvement,
    min_recall: float = settings.min_recall,
) -> tuple[bool, str]:
    """Pure promotion rule logic (easy to unit test without MLflow).

    Rule:
    - Challenger recall must meet >= min_recall.
    - If no champion exists, auto-promote when recall passes.
    - Otherwise, challenger PR-AUC >= champion PR-AUC + min_improvement.
    """
    if challenger_recall < min_recall:
        return (
            False,
            f"Rejected: challenger recall {challenger_recall:.4f} < min_recall {min_recall:.4f}",
        )

    if champion_pr_auc is None:
        return (
            True,
            f"Promoted: no existing champion; recall {challenger_recall:.4f} >= {min_recall:.4f}",
        )

    required_pr_auc = champion_pr_auc + min_improvement
    if challenger_pr_auc >= required_pr_auc:
        return (
            True,
            f"Promoted: challenger PR-AUC {challenger_pr_auc:.4f} >= {required_pr_auc:.4f} "
            f"(champion={champion_pr_auc:.4f} + {min_improvement:.4f}) and recall={challenger_recall:.4f}",
        )

    return (
        False,
        f"Rejected: challenger PR-AUC {challenger_pr_auc:.4f} < required {required_pr_auc:.4f} "
        f"(champion={champion_pr_auc:.4f} + {min_improvement:.4f})",
    )


def promote_challenger(model_name: str = settings.model_name) -> PromotionDecision:
    """Compare challenger vs champion in MLflow Model Registry and promote if eligible."""
    tracking_uri = resolve_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    challenger_mv = client.get_model_version_by_alias(model_name, settings.challenger_alias)
    challenger_run = client.get_run(challenger_mv.run_id)
    challenger_pr_auc = float(challenger_run.data.metrics.get("pr_auc", 0.0))
    challenger_recall = float(challenger_run.data.metrics.get("recall", 0.0))

    champion_version: str | None = None
    champion_pr_auc: float | None = None
    try:
        champion_mv = client.get_model_version_by_alias(model_name, settings.model_alias)
        champion_version = str(champion_mv.version)
        champion_run = client.get_run(champion_mv.run_id)
        champion_pr_auc = float(champion_run.data.metrics.get("pr_auc", 0.0))
    except Exception:
        logger.info("No existing '%s' alias found for %s.", settings.model_alias, model_name)

    should_promote, reason = evaluate_promotion(
        challenger_pr_auc=challenger_pr_auc,
        challenger_recall=challenger_recall,
        champion_pr_auc=champion_pr_auc,
    )

    if should_promote:
        client.set_registered_model_alias(
            name=model_name,
            alias=settings.model_alias,
            version=str(challenger_mv.version),
        )
        logger.info("Promotion decision for v%s: %s", challenger_mv.version, reason)
    else:
        logger.warning("Promotion decision for v%s: %s", challenger_mv.version, reason)

    return PromotionDecision(
        promoted=should_promote,
        challenger_version=str(challenger_mv.version),
        champion_version=champion_version,
        reason=reason,
    )


if __name__ == "__main__":
    setup_logging()
    decision = promote_challenger()
    logger.info("Decision: %s", decision)
