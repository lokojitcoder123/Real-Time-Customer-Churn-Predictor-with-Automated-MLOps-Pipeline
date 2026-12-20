"""Integration tests for the FastAPI Churn Prediction endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api import main as api_main
from src.config import settings
from src.data.generate_data import generate_synthetic_churn_data
from src.features.build_features import ChurnFeatureEngineer, build_preprocessor


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Create a TestClient with a lightweight fitted pipeline loaded in memory."""
    df = generate_synthetic_churn_data(n_rows=400, seed=42)
    X = df.drop(columns=["churned"])
    y = df["churned"]

    pipe = Pipeline(
        steps=[
            ("feature_engineering", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    pipe.fit(X, y)

    api_main.model_manager.pipeline = pipe
    api_main.model_manager.model_version = "test-1"
    api_main.model_manager.alias = "champion"
    api_main.model_manager.threshold = 0.50
    api_main.model_manager.metrics = {"roc_auc": 0.88, "pr_auc": 0.78}

    return TestClient(api_main.app, raise_server_exceptions=False)


def _sample_payload(user_id: str = "u_10293") -> dict:
    return {
        "user_id": user_id,
        "plan_type": "pro",
        "contract_type": "monthly",
        "tenure_days": 210,
        "monthly_charges": 49.0,
        "logins_last_7d": 1,
        "logins_last_30d": 6,
        "avg_session_minutes": 8.5,
        "features_used_count": 3,
        "support_tickets_30d": 2,
        "failed_payments_90d": 1,
        "days_since_last_login": 12,
        "seats_count": 5,
        "nps_score": 4,
    }


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_model_info_and_metrics(client: TestClient) -> None:
    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["model_version"] == "test-1"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "churn_api_requests_total" in metrics.text


def test_predict_valid_returns_200(client: TestClient) -> None:
    resp = client.post("/predict", json=_sample_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "u_10293"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_label"] in (0, 1)
    assert body["risk_tier"] in ("low", "medium", "high")
    assert len(body["top_factors"]) > 0


def test_predict_invalid_returns_422(client: TestClient) -> None:
    bad = _sample_payload()
    bad["days_since_last_login"] = 999  # outside [0, 120]
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_batch(client: TestClient) -> None:
    payload = {"users": [_sample_payload("u_1"), _sample_payload("u_2")]}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_admin_reload_requires_api_key(client: TestClient) -> None:
    resp = client.post("/admin/reload-model")
    assert resp.status_code == 401

    resp_bad = client.post("/admin/reload-model", headers={"X-API-Key": "wrong-key"})
    assert resp_bad.status_code == 401

    resp_ok = client.post(
        "/admin/reload-model",
        headers={"X-API-Key": settings.admin_api_key},
    )
    assert resp_ok.status_code == 200
