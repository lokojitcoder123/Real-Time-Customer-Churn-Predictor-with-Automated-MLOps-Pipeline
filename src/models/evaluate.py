"""Model evaluation metrics and diagnostic artifact generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute core binary classification metrics at the given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def save_evaluation_artifacts(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    feature_names: list[str],
    output_dir: Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Generate confusion matrix, ROC curve, PR curve, feature list, and text report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_prob >= threshold).astype(int)
    tag = f"{prefix}_" if prefix else ""

    # 1. Confusion Matrix
    cm_path = output_dir / f"{tag}confusion_matrix.png"
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    roc_path = output_dir / f"{tag}roc_curve.png"
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    pr_path = output_dir / f"{tag}pr_curve.png"
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)

    # 4. Feature list JSON
    feat_path = output_dir / f"{tag}feature_list.json"
    feat_path.write_text(json.dumps({"features": feature_names}, indent=2), encoding="utf-8")

    # 5. Classification report text
    report_path = output_dir / f"{tag}classification_report.txt"
    report_txt = classification_report(y_true, y_pred, target_names=["Retained", "Churned"])
    report_path.write_text(report_txt, encoding="utf-8")

    return {
        "confusion_matrix": cm_path,
        "roc_curve": roc_path,
        "pr_curve": pr_path,
        "feature_list": feat_path,
        "classification_report": report_path,
    }


def extract_feature_importances(pipeline: Any, feature_names: list[str]) -> dict[str, float]:
    """Extract normalized global feature importances or absolute coefficients from a fitted pipeline."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
    else:
        return {}

    total = raw.sum()
    if total > 0:
        raw = raw / total

    if len(raw) != len(feature_names):
        return {}
    return {name: float(val) for name, val in zip(feature_names, raw)}
