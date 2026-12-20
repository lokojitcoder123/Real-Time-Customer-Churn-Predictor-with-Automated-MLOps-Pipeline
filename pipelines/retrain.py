"""Idempotent end-to-end automated retraining pipeline.

Steps:
1. Validate raw data (or generate synthetic data if missing)
2. Build features, train & compare candidate models, log to MLflow
3. Register best model as 'challenger'
4. Conditionally promote 'challenger' to 'champion'
5. Notify running FastAPI service via POST /admin/reload-model
"""

from __future__ import annotations

import logging

import requests

from src.config import settings, setup_logging
from src.data.generate_data import generate_synthetic_churn_data, save_raw_data
from src.data.validate import load_and_validate
from src.models.promote import PromotionDecision, promote_challenger
from src.models.register import register_challenger
from src.models.train import run_training

logger = logging.getLogger(__name__)


def reload_api_model() -> bool:
    """Ask the running API to reload the champion model without restart."""
    url = f"{settings.api_url.rstrip('/')}/admin/reload-model"
    try:
        resp = requests.post(
            url,
            headers={"X-API-Key": settings.admin_api_key},
            timeout=5,
        )
        if resp.status_code == 200:
            logger.info("Successfully reloaded API model: %s", resp.json())
            return True
        logger.warning("API reload returned status %d: %s", resp.status_code, resp.text)
        return False
    except requests.RequestException as exc:
        logger.info("API not reachable at %s (%s); skipping live reload.", url, exc)
        return False


def run_retraining_pipeline() -> PromotionDecision:
    """Execute the full idempotent retraining workflow."""
    if not settings.raw_data_path.exists():
        logger.info("Raw data missing; generating synthetic dataset...")
        save_raw_data(generate_synthetic_churn_data())

    # Step 1: Validate data
    load_and_validate(settings.raw_data_path)

    # Step 2: Feature engineering, model training, tuning, thresholding, MLflow logging
    train_summary = run_training(settings.raw_data_path)
    best_run_id = str(train_summary["best_run_id"])

    # Step 3: Register challenger
    register_challenger(best_run_id)

    # Step 4: Conditional promotion
    decision = promote_challenger()

    # Step 5: Reload live API if promoted and reachable
    if decision.promoted:
        reload_api_model()

    return decision


if __name__ == "__main__":
    setup_logging()
    final_decision = run_retraining_pipeline()
    logger.info("Retraining pipeline finished: %s", final_decision)
