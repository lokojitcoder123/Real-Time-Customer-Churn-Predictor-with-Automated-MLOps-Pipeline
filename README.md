# Real-Time Customer Churn Predictor with Automated MLOps Pipeline

[![CI](https://github.com/lokojitcoder123/Real-Time-Customer-Churn-Predictor-with-Automated-MLOps-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/lokojitcoder123/Real-Time-Customer-Churn-Predictor-with-Automated-MLOps-Pipeline/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)](https://docs.docker.com/compose/)

An end-to-end, production-style MLOps system for a subscription SaaS platform that predicts which users are likely to churn within the next 30 days — enabling retention teams to intervene early.

The pipeline covers data validation, feature engineering, model training and tuning, MLflow experiment tracking and model registry, cost-sensitive thresholding, real-time REST inference with FastAPI, monitoring and drift detection (Prometheus + Grafana + PSI/KS), containerization with Docker Compose, automated retraining, and CI/CD with GitHub Actions.

> **Note:** If no external CSV is placed in `data/raw/`, the pipeline generates a 20,000-row synthetic SaaS dataset (`src/data/generate_data.py`, seed `42`). Synthetic data is for demonstration purposes only.

---

## Table of Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
  - [Option A — Docker Compose (Recommended)](#option-a--docker-compose-recommended)
  - [Option B — Local Development](#option-b--local-development)
- [API Reference](#api-reference)
- [Dataset and Feature Engineering](#dataset-and-feature-engineering)
- [Model Performance](#model-performance)
- [MLOps Lifecycle](#mlops-lifecycle)
- [Testing and Code Quality](#testing-and-code-quality)
- [Monitoring and Observability](#monitoring-and-observability)
- [CI/CD](#cicd)
- [Screenshots](#screenshots)
- [Limitations, Ethics, and Roadmap](#limitations-ethics-and-roadmap)
- [License](#license)

---

## Highlights

- **End-to-end automation** — validate → engineer features → cross-validate → tune → register → promote → serve → monitor → retrain.
- **Governed model promotion** — a challenger is promoted to `@champion` only if it clears recall and PR-AUC improvement gates.
- **Cost-sensitive decisions** — the operating threshold is optimized against business cost (missed churner vs. false alarm), not arbitrarily set to `0.50`.
- **Production-ready serving** — validated Pydantic schemas, batch prediction, risk tiers, top contributing factors, structured JSON logging, and health/readiness probes.
- **Drift-aware** — rolling PSI and KS tests against a reference dataset feed Prometheus alerts that trigger retraining.
- **Fully containerized** — API, MLflow, Prometheus, and Grafana run together with a single `docker compose up` command.

---

## Architecture

```mermaid
flowchart LR
    A[Raw CSV / Synthetic Generator] --> B[Data Validation Gate]
    B --> C[Feature Engineering & ColumnTransformer]
    C --> D[5-Fold Stratified CV & RandomizedSearchCV]
    D --> E[MLflow Tracking & Model Registry]
    E -->|Promote @challenger -> @champion| F[FastAPI /predict Service]
    F -->|/metrics| G[Prometheus]
    G --> H[Grafana Dashboard & Alerts]
    F -->|PSI > 0.20 on 3+ features| I[Automated Retraining Pipeline]
    I --> B
```

**Flow:** Raw data is validated before it can enter training. Features are engineered inside a single scikit-learn `Pipeline` (so training and inference always apply identical transforms), candidates are compared with 5-fold stratified cross-validation, the best is tuned, and the tuned model is registered in MLflow as `@challenger`. Only gated improvements promote to `@champion`, which the FastAPI service loads (with a local `joblib` fallback if MLflow is unreachable). Live traffic is scored, monitored for drift, and drift or scheduled retraining re-enters the pipeline at validation.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.12 (3.10+ compatible) |
| ML & Data | `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `pyarrow` |
| Experiment Tracking & Registry | MLflow (SQLite backend, `@challenger` / `@champion` aliases) |
| API Serving | FastAPI, Uvicorn, Pydantic v2 |
| Monitoring & Alerting | `prometheus-client`, Prometheus, Grafana |
| Containers & CI/CD | Docker (multi-stage, non-root), Docker Compose, GitHub Actions |
| Testing & Linting | `pytest`, `pytest-cov`, `httpx`, `ruff` |

All dependency versions are pinned in [`requirements.txt`](requirements.txt).

---

## Project Structure

```text
├── .github/workflows/
│   ├── ci.yml                     # Lint, tests (≥70% coverage), Docker build on push/PR
│   └── retrain.yml                # Weekly cron + manual workflow_dispatch retraining
├── data/
│   ├── raw/                       # Raw or synthetic CSV input
│   ├── processed/                 # Intermediate processed artifacts
│   └── reference/                 # reference.parquet for drift detection
├── docker/
│   ├── Dockerfile.api             # Multi-stage slim image (non-root + HEALTHCHECK)
│   └── Dockerfile.mlflow          # MLflow tracking & registry server
├── docs/screenshots/              # MLflow UI screenshots
├── monitoring/
│   ├── prometheus.yml             # 5s scrape config for FastAPI /metrics
│   ├── alert_rules.yml            # HighErrorRate, HighLatency, DataDrift, NoTraffic
│   └── grafana/                   # Provisioning + churn_dashboard.json
├── notebooks/eda.ipynb            # Exploratory data analysis with insights
├── pipelines/retrain.py           # Idempotent validate → train → register → promote → reload
├── reports/model_comparison.csv   # Per-model evaluation results
├── src/
│   ├── config.py                  # Central Pydantic settings loaded from .env
│   ├── simulate_stream.py         # Traffic generator (with --drift flag)
│   ├── api/
│   │   ├── main.py                # FastAPI endpoints, JSON logging, observability middleware
│   │   ├── model_loader.py        # MLflow @champion loader + local joblib fallback
│   │   ├── schemas.py             # Pydantic v2 request/response schemas
│   │   └── security.py            # Constant-time X-API-Key check for admin routes
│   ├── data/
│   │   ├── generate_data.py       # 20,000-row synthetic SaaS churn generator (seed=42)
│   │   ├── preprocess.py          # Dataset loader + SHA-256 data lineage hash
│   │   └── validate.py            # Schema, range, uniqueness, target & missingness gate
│   ├── features/build_features.py # ChurnFeatureEngineer + ColumnTransformer Pipeline
│   ├── models/
│   │   ├── train.py               # Candidate CV, RandomizedSearchCV tuning, MLflow logging
│   │   ├── evaluate.py            # Metrics + ROC/PR curves, confusion matrix, feature importances
│   │   ├── threshold.py           # Cost-sensitive threshold optimization
│   │   ├── register.py            # Registers best run as @challenger
│   │   └── promote.py             # Conditional @challenger → @champion promotion
│   └── monitoring/
│       ├── drift.py               # Rolling-window PSI & two-sample KS drift detector
│       └── metrics.py             # Prometheus counters, gauges, histograms
├── tests/                         # Unit & integration tests (23 tests)
├── .env.example
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Prerequisites

- **Python 3.12** (for local development) with `pip` and `venv`
- **Docker Desktop / Docker Engine** with Docker Compose v2 (for the containerized setup)
- **Git**

> The API requires a trained model artifact to serve predictions. The Docker image bundles the local fallback model (`models/champion_pipeline.joblib`) if one exists at build time — run the training pipeline once before building for a fully ready API (see Quick Start).

---

## Configuration

All settings are loaded from environment variables / a `.env` file via Pydantic Settings (`src/config.py`). Copy the template and adjust for your environment:

```bash
cp .env.example .env        # Windows (PowerShell): Copy-Item .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking / registry URI |
| `MODEL_NAME` | `churn-predictor` | Registered model name |
| `MODEL_ALIAS` | `champion` | Alias served by the API |
| `ADMIN_API_KEY` | *(change in production)* | Key required for `POST /admin/reload-model` (`X-API-Key` header) |
| `RISK_LOW` / `RISK_HIGH` | `0.30` / `0.60` | Churn-probability bounds for `low` / `medium` / `high` risk tiers |
| `COST_FALSE_NEGATIVE` / `COST_FALSE_POSITIVE` | `500` / `50` | Cost matrix used to select the decision threshold |
| `MIN_RECALL` | `0.70` | Minimum challenger recall required for promotion |
| `MIN_IMPROVEMENT` | `0.005` | Minimum PR-AUC improvement over the current champion |
| `DRIFT_WINDOW_SIZE` | `1000` | Rolling window size for drift detection |
| `PSI_THRESHOLD` | `0.20` | PSI level flagged as significant drift |
| `LOG_LEVEL` | `INFO` | Application log level |
| `API_URL` | `http://localhost:8000` | Base URL used by the traffic simulator |

> **Security:** Always replace `ADMIN_API_KEY` with a strong secret outside local development, and never commit your real `.env` file.

---

## Quick Start

### Option A — Docker Compose (Recommended)

Runs MLflow, FastAPI, Prometheus, and Grafana as containers.

```bash
# 1. Configure environment
cp .env.example .env

# 2. (Optional, recommended) Train a model so the API starts ready
python -m pip install -r requirements.txt
python -m pipelines.retrain

# 3. Build and start all services
docker compose up --build -d

# 4. Verify the API is live
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

| Service | URL | Purpose | Credentials |
|---|---|---|---|
| FastAPI Swagger Docs | http://localhost:8000/docs | Interactive API documentation & live `/predict` testing | — |
| MLflow UI | http://localhost:5000 | Experiments, metrics, artifacts, Model Registry | — |
| Prometheus | http://localhost:9090 | Metrics scraping & alert-rule evaluation | — |
| Grafana | http://localhost:3000 | Auto-provisioned MLOps & drift dashboard | `admin` / `admin` |

Simulate live traffic (normal, or drifted to trigger the `DataDrift` alert):

```bash
# Normal traffic — 5 req/s for 60s
python -m src.simulate_stream --rps 5 --duration 60

# Shifted distributions — PSI > 0.20 expected
python -m src.simulate_stream --rps 10 --duration 60 --drift

# Or via the Compose "simulate" profile
docker compose --profile simulate up simulator
```

Stop everything:

```bash
docker compose down
```

### Option B — Local Development

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

# 2. Install pinned dependencies and configure environment
pip install -r requirements.txt
cp .env.example .env

# 3. Generate and validate the dataset
python -m src.data.generate_data
python -m src.data.validate

# 4. Train, register, and promote the model
python -m pipelines.retrain

# 5. Launch the MLflow UI (in a separate terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 6. Start the FastAPI service (in a separate terminal)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

> **Using your own dataset:** Place a CSV in `data/raw/` (e.g., Telco Customer Churn) and, if needed, extend `EXTERNAL_COLUMN_MAPPING` in `src/config.py`. The validation gate must pass before training proceeds.

**Make shortcuts** (Linux/macOS; on Windows use the `python -m ...` equivalents above): `make install`, `make data`, `make validate`, `make train`, `make serve`, `make retrain`, `make simulate`, `make test`, `make lint`, `make up`, `make down`.

---

## API Reference

Interactive documentation is available at **http://localhost:8000/docs** when the API is running.

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/predict` | None | Churn probability, binary label, risk tier, and top contributing factors for one user |
| `POST` | `/predict/batch` | None | Batch predictions for up to 1,000 users |
| `GET` | `/health` | None | Liveness probe |
| `GET` | `/ready` | None | Readiness probe — `200` only when a model is loaded |
| `GET` | `/model-info` | None | Active model name, version, alias, metrics, threshold, training time |
| `GET` | `/metrics` | None | Prometheus exposition metrics |
| `POST` | `/admin/reload-model` | `X-API-Key` | Hot-reload `@champion` from MLflow without restarting |

### Example — Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "u_10293",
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
    "nps_score": 4
  }'
```

```json
{
  "user_id": "u_10293",
  "churn_probability": 0.7421,
  "churn_label": 1,
  "risk_tier": "high",
  "model_version": "3",
  "top_factors": [
    { "feature": "days_since_last_login", "direction": "increases_risk" },
    { "feature": "logins_last_7d", "direction": "decreases_risk" },
    { "feature": "failed_payments_90d", "direction": "increases_risk" }
  ]
}
```

> The response above is illustrative; exact values depend on the loaded model version. Request fields are strictly range-validated (e.g., `tenure_days` 1–1500, `monthly_charges` 0–500, `nps_score` 0–10) — see `src/api/schemas.py` for the full schema. Invalid payloads return `422`.

### Example — Batch Prediction & Model Reload

```bash
# Batch (up to 1,000 users)
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"users": [ { "...same fields as above..." } ]}'

# Hot-reload the champion model (admin only)
curl -X POST http://localhost:8000/admin/reload-model \
  -H "X-API-Key: <your ADMIN_API_KEY>"
```

---

## Dataset and Feature Engineering

- **Dataset:** 20,000 rows (seed `42`), ~22.6% churn rate, ~3% missing values injected into `nps_score` and `avg_session_minutes`.
- **Validation gate (`src/data/validate.py`):** required columns, numeric ranges, categorical values, unique `user_id`, binary target (`0`/`1`), and `< 10%` missingness per column. Training aborts if the gate fails.
- **Derived features (`src/features/build_features.py`):**
  - `login_trend = logins_last_7d / (logins_last_30d / 4 + 1)` — recent-vs-baseline engagement shift
  - `engagement_score` — weighted combination of `logins_last_30d`, `avg_session_minutes`, and `features_used_count`
  - `payment_risk_flag` — `1` if `failed_payments_90d >= 1`, else `0`
  - `tickets_per_tenure = support_tickets_30d / (tenure_days / 30 + 1)`
- **Preprocessing:** a `ColumnTransformer` (median imputation + `StandardScaler` for numeric; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical) bundled inside the saved scikit-learn `Pipeline`, guaranteeing identical transforms at training and inference time. Data lineage is tracked with a SHA-256 hash of the training dataset, logged to MLflow.

---

## Model Performance

Evaluated on a stratified 80/20 split (16,000 train / 4,000 test) with 5-fold `StratifiedKFold` CV. Full results are written to [`reports/model_comparison.csv`](reports/model_comparison.csv) on every training run.

| Model | Stage | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | baseline | 0.7126 | 0.8859 | 0.7163 | 0.5225 | 0.8361 | 0.6431 | 0.500 |
| RandomForestClassifier | baseline | 0.6684 | 0.8722 | 0.6746 | 0.6775 | 0.4862 | 0.5661 | 0.500 |
| HistGradientBoostingClassifier | baseline | 0.6985 | 0.8804 | 0.7072 | 0.5216 | 0.8173 | 0.6368 | 0.500 |
| **LogisticRegression (Champion)** | **tuned** | **0.7127** | **0.8860** | **0.7162** | **0.4053** | **0.9313** | **0.5648** | **0.265** |

**Champion rationale:** the tuned `LogisticRegression` achieved the highest CV PR-AUC and hold-out ROC-AUC (`0.8860 ≥ 0.85`). With cost-sensitive thresholding at `0.265`, recall rises to `0.9313` (≥ `0.70`) — deliberately trading precision for far fewer missed churners, consistent with a $500 false-negative cost vs. $50 false-positive cost — while keeping inference fast (p95 ≈ 73 ms < 100 ms).

---

## MLOps Lifecycle

1. **Training & tuning (`src/models/train.py`)** — three candidates are compared with 5-fold stratified CV (scored on PR-AUC, appropriate for the imbalanced target); the best is tuned with `RandomizedSearchCV` (8 iterations, scored on average precision). Every run logs parameters, metrics, evaluation artifacts, feature importances, data hash, and a model signature to MLflow, plus a local `joblib` fallback copy.
2. **Cost-sensitive thresholding (`src/models/threshold.py`)** — sweeps out-of-fold validation probabilities (no test leakage) to minimize `COST_FALSE_NEGATIVE × FN + COST_FALSE_POSITIVE × FP`.
3. **Registry & promotion (`register.py`, `promote.py`)** — the tuned pipeline is registered as `churn-predictor@challenger`. Promotion to `@champion` requires **all** of: challenger recall ≥ `MIN_RECALL`, and challenger PR-AUC ≥ champion PR-AUC + `MIN_IMPROVEMENT` (or no champion exists yet).
4. **Serving (`src/api/`)** — the API loads `@champion` at startup (falling back to the local artifact), applies the stored threshold and risk tiers, returns the top-3 contributing factors per prediction, and records request/prediction metrics on every call. `POST /admin/reload-model` hot-swaps a newly promoted champion without a restart.
5. **Drift detection (`src/monitoring/drift.py`)** — incoming payloads (rolling window, default 1,000) are compared against training reference data with **PSI** and a two-sample **KS** test, exposed as `churn_feature_psi` / `churn_feature_ks_pvalue`. PSI > `0.20` on 3+ features logs a warning and flags retraining.
6. **Automated retraining (`pipelines/retrain.py`)** — an idempotent validate → train → register → promote → reload pipeline, triggered manually, on a weekly schedule, or after drift alerts.

---

## Testing and Code Quality

```bash
# Lint
ruff check src tests pipelines

# Unit + integration tests with coverage gate (≥ 70%)
pytest --cov=src --cov-report=term-missing --cov-fail-under=70
```

The suite (23 tests across API, validation, features, models, promotion, and drift) runs in CI on every push and pull request. `make lint` / `make test` wrap the same commands.

---

## Monitoring and Observability

- **Prometheus** scrapes `GET /metrics` every 5s (`monitoring/prometheus.yml`): request counts/latency by endpoint, prediction counts by risk tier, error counts, drift gauges (PSI, KS p-value), and model-info gauges.
- **Alert rules** (`monitoring/alert_rules.yml`): `HighErrorRate`, `HighLatency`, `DataDrift` (PSI breach), and `NoTraffic`.
- **Grafana** is auto-provisioned with the Prometheus datasource and the churn MLOps dashboard (`monitoring/grafana/dashboards/churn_dashboard.json`) — open http://localhost:3000 after `docker compose up` and generating traffic with the simulator.
- **Logging:** structured JSON per request (request ID, endpoint, status, latency). Raw payloads and PII are never logged.

---

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Push / PR to `main` or `master` | Installs dependencies, runs `ruff`, generates data, runs tests with ≥70% coverage gate, builds the API Docker image |
| [`retrain.yml`](.github/workflows/retrain.yml) | Weekly cron (Sun 02:00 UTC) + manual `workflow_dispatch` | Runs the full retraining pipeline against SQLite MLflow and uploads `reports/` and `models/threshold.json` as build artifacts |

---

## Screenshots

### MLflow — Experiments and Runs

![MLflow Experiments](docs/screenshots/mlflow_experiments.png)

### MLflow — Model Signature and Input Schema

![MLflow Model Schema](docs/screenshots/mlflow_model_schema.png)

### MLflow — Run Metrics

![MLflow Metrics](docs/screenshots/mlflow_metrics.png)

> Grafana dashboard and FastAPI Swagger screenshots can be captured locally from http://localhost:3000 and http://localhost:8000/docs after starting the stack.

---

## Limitations, Ethics, and Roadmap

- **Limitations:** synthetic data by default; no online feature store; single-node Docker Compose deployment; heuristic (importance-weighted) feature attributions rather than per-request SHAP.
- **Ethical considerations:** no PII or raw payloads are logged; retention interventions should be monitored for fairness across `plan_type` segments (recall/precision parity) and keep a **human-in-the-loop** before any account action is taken on a prediction.
- **Roadmap:** Feast online feature store, Kafka event streaming, per-request SHAP explanations, shadow/A-B deployments, Kubernetes Helm charts, and Evidently AI drift reports.

---

## License

Released under the [MIT License](LICENSE).
