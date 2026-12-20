"""FastAPI application for real-time customer churn prediction."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.model_loader import ModelManager
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.api.security import verify_admin_api_key
from src.config import settings
from src.monitoring.drift import DriftDetector
from src.monitoring.metrics import (
    ERROR_COUNT,
    PREDICTION_COUNT,
    PREDICTION_PROBABILITY,
    REQUEST_COUNT,
    REQUEST_LATENCY,
)

# Configure structured JSON logger for API requests (never logs PII or raw payloads)
logger = logging.getLogger("churn_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    logger.addHandler(handler)
logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))


def log_json(level: str, event: str, **fields: object) -> None:
    payload = {"event": event, **fields}
    getattr(logger, level)(json.dumps(payload))


model_manager = ModelManager()
drift_detector = DriftDetector()


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_manager.load()
    log_json("info", "api_startup", model_ready=model_manager.is_ready, version=model_manager.model_version)
    yield
    log_json("info", "api_shutdown")


app = FastAPI(
    title="Real-Time Customer Churn Predictor",
    version="1.0.0",
    description="Production-style churn prediction API with MLflow registry, Prometheus metrics, and drift detection.",
    lifespan=lifespan,
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())
    endpoint = request.url.path
    start = time.perf_counter()

    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        ERROR_COUNT.labels(endpoint=endpoint).inc()
        REQUEST_COUNT.labels(endpoint=endpoint, status="500").inc()
        log_json("error", "unhandled_exception", request_id=request_id, endpoint=endpoint)
        raise

    duration = time.perf_counter() - start
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
    REQUEST_COUNT.labels(endpoint=endpoint, status=str(status_code)).inc()
    if status_code >= 500:
        ERROR_COUNT.labels(endpoint=endpoint).inc()

    response.headers["X-Request-ID"] = request_id
    log_json(
        "info",
        "http_request",
        request_id=request_id,
        method=request.method,
        endpoint=endpoint,
        status=status_code,
        latency_ms=round(duration * 1000.0, 2),
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    """Readiness probe: returns 200 only when a model is loaded."""
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )
    return {"status": "ready", "model_version": model_manager.model_version}


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Return active model metadata."""
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )
    return ModelInfoResponse(
        model_name=model_manager.model_name,
        model_version=model_manager.model_version,
        alias=model_manager.alias,
        metrics=model_manager.metrics,
        threshold=model_manager.threshold,
        trained_at=model_manager.trained_at,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict churn probability and risk tier for a single user."""
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )

    item = payload.model_dump()
    result = model_manager.predict_batch([item])[0]

    PREDICTION_COUNT.labels(risk_tier=result["risk_tier"]).inc()
    PREDICTION_PROBABILITY.observe(result["churn_probability"])
    drift_detector.record_requests([item])

    return PredictResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    """Predict churn for up to 1000 users in a single request."""
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )

    items = [u.model_dump() for u in payload.users]
    results = model_manager.predict_batch(items)

    for res in results:
        PREDICTION_COUNT.labels(risk_tier=res["risk_tier"]).inc()
        PREDICTION_PROBABILITY.observe(res["churn_probability"])
    drift_detector.record_requests(items)

    return BatchPredictResponse(
        predictions=[PredictResponse(**r) for r in results],
        count=len(results),
    )


@app.get("/metrics")
def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/admin/reload-model")
def reload_model(_: str = Depends(verify_admin_api_key)) -> dict[str, str]:
    """Reload the champion model from MLflow without restarting the API."""
    model_manager.load()
    drift_detector.reload_reference()
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to reload model",
        )
    log_json("info", "model_reloaded", version=model_manager.model_version)
    return {"status": "reloaded", "model_version": model_manager.model_version}
