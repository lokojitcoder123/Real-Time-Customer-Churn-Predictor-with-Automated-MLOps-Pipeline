"""Unit tests for model promotion rules."""

from __future__ import annotations

from src.models.promote import evaluate_promotion


def test_auto_promote_when_no_champion() -> None:
    promoted, reason = evaluate_promotion(
        challenger_pr_auc=0.72,
        challenger_recall=0.75,
        champion_pr_auc=None,
        min_improvement=0.005,
        min_recall=0.70,
    )
    assert promoted is True
    assert "no existing champion" in reason


def test_promote_when_challenger_improves_enough() -> None:
    promoted, reason = evaluate_promotion(
        challenger_pr_auc=0.76,
        challenger_recall=0.74,
        champion_pr_auc=0.75,
        min_improvement=0.005,
        min_recall=0.70,
    )
    assert promoted is True
    assert "Promoted" in reason


def test_reject_when_improvement_below_threshold() -> None:
    promoted, reason = evaluate_promotion(
        challenger_pr_auc=0.752,
        challenger_recall=0.74,
        champion_pr_auc=0.75,
        min_improvement=0.005,
        min_recall=0.70,
    )
    assert promoted is False
    assert "Rejected" in reason


def test_reject_when_recall_too_low() -> None:
    promoted, reason = evaluate_promotion(
        challenger_pr_auc=0.85,
        challenger_recall=0.65,
        champion_pr_auc=0.70,
        min_improvement=0.005,
        min_recall=0.70,
    )
    assert promoted is False
    assert "recall" in reason
