"""Traffic simulator for testing real-time predictions and triggering drift alerts."""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import requests

from src.config import settings, setup_logging

logger = logging.getLogger(__name__)


def build_random_payload(rng: np.random.Generator, idx: int, drift: bool = False) -> dict:
    """Build a valid PredictRequest payload; shifts distributions when drift=True."""
    plan = str(rng.choice(["free", "basic", "pro", "enterprise"]))
    contract = "monthly" if drift else str(rng.choice(["monthly", "annual"], p=[0.65, 0.35]))

    if drift:
        # Deliberately shift multiple numeric features to trigger PSI > 0.20
        days_since_last_login = int(rng.integers(60, 120))
        failed_payments = int(rng.integers(3, 6))
        support_tickets = int(rng.integers(8, 20))
        logins_30d = int(rng.integers(0, 5))
        logins_7d = int(rng.integers(0, 2))
        monthly_charges = float(np.round(rng.uniform(300.0, 495.0), 2))
    else:
        days_since_last_login = int(rng.integers(0, 45))
        failed_payments = int(rng.choice([0, 1, 2], p=[0.8, 0.15, 0.05]))
        support_tickets = int(rng.poisson(1.4))
        logins_30d = int(rng.integers(5, 60))
        logins_7d = int(rng.integers(0, min(15, logins_30d + 1)))
        monthly_charges = float(np.round(rng.uniform(0.0, 260.0), 2))

    return {
        "user_id": f"sim_{idx:06d}",
        "plan_type": plan,
        "contract_type": contract,
        "tenure_days": int(rng.integers(15, 1200)),
        "monthly_charges": monthly_charges,
        "logins_last_7d": logins_7d,
        "logins_last_30d": logins_30d,
        "avg_session_minutes": float(np.round(rng.uniform(5.0, 90.0), 2)),
        "features_used_count": int(rng.integers(1, 25)),
        "support_tickets_30d": min(support_tickets, 20),
        "failed_payments_90d": min(failed_payments, 6),
        "days_since_last_login": days_since_last_login,
        "seats_count": int(rng.integers(1, 50)),
        "nps_score": float(rng.integers(0, 11)),
    }


def simulate_traffic(
    api_url: str,
    rps: float,
    duration_seconds: int,
    drift: bool,
) -> None:
    """Send requests to POST /predict at the configured rate."""
    rng = np.random.default_rng(settings.random_state)
    endpoint = f"{api_url.rstrip('/')}/predict"
    interval = 1.0 / max(rps, 0.1)
    end_time = time.time() + duration_seconds
    sent = 0
    errors = 0

    logger.info(
        "Starting traffic simulator -> %s (rps=%.1f, duration=%ds, drift=%s)",
        endpoint,
        rps,
        duration_seconds,
        drift,
    )

    while time.time() < end_time:
        loop_start = time.perf_counter()
        payload = build_random_payload(rng, sent + 1, drift=drift)
        try:
            resp = requests.post(endpoint, json=payload, timeout=5)
            if resp.status_code >= 400:
                errors += 1
        except requests.RequestException:
            errors += 1
        sent += 1

        elapsed = time.perf_counter() - loop_start
        sleep_time = interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    logger.info("Simulation complete: sent=%d, errors=%d", sent, errors)


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description="Simulate churn prediction traffic.")
    parser.add_argument("--api-url", default=settings.api_url, help="Base URL of the Churn API")
    parser.add_argument("--rps", type=float, default=5.0, help="Requests per second")
    parser.add_argument("--duration", type=int, default=30, help="Duration in seconds")
    parser.add_argument("--drift", action="store_true", help="Shift feature distributions to trigger drift")
    args = parser.parse_args()
    simulate_traffic(args.api_url, args.rps, args.duration, args.drift)
