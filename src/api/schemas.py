"""Pydantic v2 request and response schemas with strict range validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TopFactor(BaseModel):
    """Feature attribution summary for a single prediction."""

    feature: str
    direction: Literal["increases_risk", "decreases_risk"]


class PredictRequest(BaseModel):
    """Single-user churn prediction payload."""

    user_id: str = Field(..., min_length=1, max_length=128, description="Unique user identifier")
    plan_type: Literal["free", "basic", "pro", "enterprise"]
    contract_type: Literal["monthly", "annual"]
    tenure_days: int = Field(..., ge=1, le=1500)
    monthly_charges: float = Field(..., ge=0.0, le=500.0)
    logins_last_7d: int = Field(..., ge=0, le=50)
    logins_last_30d: int = Field(..., ge=0, le=200)
    avg_session_minutes: float | None = Field(default=None, ge=0.0, le=240.0)
    features_used_count: int = Field(..., ge=0, le=30)
    support_tickets_30d: int = Field(..., ge=0, le=20)
    failed_payments_90d: int = Field(..., ge=0, le=6)
    days_since_last_login: int = Field(..., ge=0, le=120)
    seats_count: int = Field(..., ge=1, le=500)
    nps_score: float | None = Field(default=None, ge=0.0, le=10.0)


class PredictResponse(BaseModel):
    """Single-user churn prediction response."""

    model_config = ConfigDict(protected_namespaces=())

    user_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_label: Literal[0, 1]
    risk_tier: Literal["low", "medium", "high"]
    model_version: str
    top_factors: list[TopFactor]


class BatchPredictRequest(BaseModel):
    """Batch prediction payload supporting up to 1000 users."""

    users: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    """Batch prediction response."""

    predictions: list[PredictResponse]
    count: int


class ModelInfoResponse(BaseModel):
    """Metadata about the currently loaded champion model."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    alias: str
    metrics: dict[str, float]
    threshold: float
    trained_at: str | None
