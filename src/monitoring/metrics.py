"""Prometheus metric definitions for the Churn Prediction API."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "churn_api_requests_total",
    "Total HTTP requests handled by the Churn API",
    ["endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "churn_api_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5),
)

ERROR_COUNT = Counter(
    "churn_api_errors_total",
    "Total unhandled or 5xx errors in the Churn API",
    ["endpoint"],
)

PREDICTION_COUNT = Counter(
    "churn_predictions_total",
    "Total predictions served segmented by risk tier",
    ["risk_tier"],
)

PREDICTION_PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Distribution of predicted churn probabilities",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)

MODEL_INFO_GAUGE = Gauge(
    "churn_model_info",
    "Currently loaded champion model version (1 = active)",
    ["version"],
)

FEATURE_PSI_GAUGE = Gauge(
    "churn_feature_psi",
    "Population Stability Index (PSI) per numeric feature against reference data",
    ["feature"],
)

FEATURE_KS_PVALUE_GAUGE = Gauge(
    "churn_feature_ks_pvalue",
    "Two-sample Kolmogorov-Smirnov test p-value per numeric feature",
    ["feature"],
)
