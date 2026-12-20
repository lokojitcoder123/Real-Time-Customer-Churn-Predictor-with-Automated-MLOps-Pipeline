# Real-Time Customer Churn Predictor with Automated MLOps Pipeline

An end-to-end, production-style MLOps system for a subscription-based SaaS platform that predicts which users are likely to churn in the next 30 days—enabling retention teams to intervene early.

The system covers **data validation**, **feature engineering**, **model training & hyperparameter tuning**, **experiment tracking & model registry (MLflow)**, **cost-sensitive decision thresholding**, **real-time REST inference (FastAPI)**, **observability & drift detection (Prometheus + Grafana + PSI/KS)**, **containerization (Docker Compose)**, **automated retraining**, and **CI/CD (GitHub Actions)**.

> **Disclaimer:** When no external CSV is placed in `data/raw/`, the pipeline generates a 20,000-row synthetic SaaS dataset (`src/data/generate_data.py`). **Synthetic data is for demonstration purposes only.**

---

## Table of Contents

- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Service URLs & Ports](#service-urls--ports)
- [Quick Start (Local)](#quick-start-local)
- [Quick Start (Docker Compose)](#quick-start-docker-compose)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Model Comparison Results](#model-comparison-results)
- [How Key MLOps Components Work](#how-key-mlops-components-work)
- [API Endpoints](#api-endpoints)
- [Screenshots](#screenshots)
- [Testing & Code Quality](#testing--code-quality)
- [Limitations, Ethics & Future Work](#limitations-ethics--future-work)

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

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language** | Python 3.12 (3.10+ compatible) |
| **ML & Data** | `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `pyarrow` |
| **Experiment Tracking & Registry** | `MLflow` (SQLite backend + Model Registry aliases `@challenger` / `@champion`) |
| **API Serving** | `FastAPI`, `Uvicorn`, `Pydantic v2` |
| **Monitoring & Alerting** | `prometheus-client`, `Prometheus`, `Grafana` |
| **Containers & CI/CD** | `Docker` (multi-stage), `docker-compose`, `GitHub Actions` |
| **Testing & Linting** | `pytest`, `pytest-cov`, `httpx`, `ruff` |

---

## Project Structure

```text
├── .github/workflows/
│   ├── ci.yml                     # Lint, pytest (>=70% cov), Docker build on push/PR
│   └── retrain.yml                # Weekly cron + manual workflow_dispatch retraining
├── data/
│   ├── raw/                       # Raw or synthetic CSV input
│   ├── processed/                 # Intermediate processed artifacts
│   └── reference/                 # reference.parquet for drift detection
├── docker/
│   ├── Dockerfile.api             # Multi-stage slim Python image (non-root + HEALTHCHECK)
│   └── Dockerfile.mlflow          # MLflow tracking & registry server
├── monitoring/
│   ├── prometheus.yml             # 5s scrape config for FastAPI /metrics
│   ├── alert_rules.yml            # HighErrorRate, HighLatency, DataDrift, NoTraffic
│   └── grafana/
│       ├── provisioning/          # Auto-provisioned Prometheus datasource & dashboard
│       └── dashboards/
│           └── churn_dashboard.json
├── notebooks/
│   └── eda.ipynb                  # Exploratory data analysis with written insights
├── pipelines/
│   └── retrain.py                 # Idempotent validate -> train -> register -> promote -> reload
├── src/
│   ├── config.py                  # Central Pydantic settings loaded from .env
│   ├── simulate_stream.py         # Traffic generator with --drift flag
│   ├── api/
│   │   ├── main.py                # FastAPI endpoints, structured JSON logging, middleware
│   │   ├── model_loader.py        # MLflow @champion loader with local joblib fallback
│   │   ├── schemas.py             # Pydantic v2 request/response schemas
│   │   └── security.py            # Constant-time X-API-Key check for admin routes
│   ├── data/
│   │   ├── generate_data.py       # 20,000-row synthetic SaaS churn generator (seed=42)
│   │   ├── preprocess.py          # Dataset loader + SHA-256 data lineage hash
│   │   └── validate.py            # Schema, range, uniqueness, target & missingness gate
│   ├── features/
│   │   └── build_features.py      # ChurnFeatureEngineer + ColumnTransformer Pipeline
│   ├── models/
│   │   ├── train.py               # Candidate CV, tuning, MLflow logging, fallback export
│   │   ├── evaluate.py            # Metrics + confusion matrix, ROC/PR curves, feature list
│   │   ├── threshold.py           # Cost-sensitive threshold optimization
│   │   ├── register.py            # Registers best run as @challenger
│   │   └── promote.py             # Conditional @challenger -> @champion promotion
│   └── monitoring/
│       ├── drift.py               # Rolling-window PSI & two-sample KS drift detector
│       └── metrics.py             # Prometheus counters, gauges, and histograms
├── tests/                         # Unit & integration tests (23 tests, >71% coverage)
├── .env.example
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt               # All dependency versions pinned
```

---

## Service URLs & Ports

| Service | URL | Purpose |
|---|---|---|
| **FastAPI Swagger Docs** | http://localhost:8000/docs | Interactive API documentation & live `/predict` testing |
| **MLflow UI** | http://localhost:5000 | Experiment runs, metrics, artifacts, and Model Registry |
| **Prometheus** | http://localhost:9090 | Metrics scraping & alert rule evaluation |
| **Grafana** | http://localhost:3000 | Auto-provisioned MLOps & drift dashboard (`admin` / `admin`) |

---

## Quick Start (Local)

1. **Create a virtual environment and install pinned dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Create your local `.env` file:**
   ```bash
   cp .env.example .env
   ```

3. **Generate & validate the dataset:**
   ```bash
   python -m src.data.generate_data
   python -m src.data.validate
   ```
   *(To use your own dataset such as Telco Customer Churn, place the CSV in `data/raw/` and adjust `EXTERNAL_COLUMN_MAPPING` in `src/config.py` if needed.)*

4. **Run the full training, registration, and promotion pipeline:**
   ```bash
   python -m pipelines.retrain
   ```

5. **Launch the MLflow UI:**
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```

6. **Start the FastAPI service:**
   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

---

## Quick Start (Docker Compose)

> **Prerequisite:** Ensure Docker Desktop / Docker Engine is running.

Start MLflow, FastAPI, Prometheus, and Grafana with a single command:

```bash
docker compose up --build -d
```

Send a sample prediction request:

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

Simulate live traffic (normal vs. drifted distributions):

```bash
# Normal traffic (5 req/s for 60s)
python -m src.simulate_stream --rps 5 --duration 60

# Shifted feature distributions to trigger DataDrift alert (PSI > 0.20)
python -m src.simulate_stream --rps 10 --duration 60 --drift

# Or via the Docker Compose simulate profile
docker compose --profile simulate up simulator
```

Stop all containers:

```bash
docker compose down
```

---

## Dataset & Feature Engineering

- **Dataset**: 20,000 rows (`seed=42`), ~22.56% churn rate, ~3% missing values injected into `nps_score` and `avg_session_minutes`.
- **Validation Gate (`src/data/validate.py`)**: Verifies required columns, numeric ranges, categorical values, unique `user_id`, binary target (`0`/`1`), and `< 10%` missingness per column.
- **Derived Features (`src/features/build_features.py`)**:
  - `login_trend = logins_last_7d / (logins_last_30d / 4 + 1)`
  - `engagement_score`: weighted combination of `logins_last_30d`, `avg_session_minutes`, and `features_used_count`
  - `payment_risk_flag`: `1` if `failed_payments_90d >= 1` else `0`
  - `tickets_per_tenure = support_tickets_30d / (tenure_days / 30 + 1)`
- **Preprocessing**: `ColumnTransformer` (median imputation + `StandardScaler` for numeric; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical) bundled inside the saved `sklearn` `Pipeline` so training and real-time inference apply identical transforms.

---

## Model Comparison Results

Evaluated on a stratified 80/20 split (16,000 train / 4,000 hold-out test) with 5-fold `StratifiedKFold` CV (`reports/model_comparison.csv`):

| Model | Stage | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test Recall | Test Precision | Test F1 | Threshold |
|---|---|---|---|---|---|---|---|---|
| `LogisticRegression` | baseline | 0.7126 | 0.8859 | 0.7163 | 0.8361 | 0.5225 | 0.6431 | 0.500 |
| `RandomForestClassifier` | baseline | 0.6684 | 0.8722 | 0.6746 | 0.4862 | 0.6775 | 0.5661 | 0.500 |
| `HistGradientBoostingClassifier` | baseline | 0.6985 | 0.8804 | 0.7072 | 0.8173 | 0.5216 | 0.6368 | 0.500 |
| **`LogisticRegression` (Champion)** | **tuned** | **0.7127** | **0.8860** | **0.7162** | **0.9313** | **0.4053** | **0.5648** | **0.265** |

**Why `LogisticRegression` was chosen:** It achieved the highest 5-fold CV PR-AUC (`0.7127`) and hold-out ROC-AUC (`0.8860 >= 0.85`), and with cost-sensitive thresholding (`0.265`) reached `0.9313` recall (`>= 0.70`) while keeping inference fast (`p95 = 72.62 ms < 100 ms`).

---

## How Key MLOps Components Work

1. **Model Registry & Promotion (`src/models/register.py`, `src/models/promote.py`)**:
   - Every trained pipeline is registered under `churn-predictor` with alias `@challenger`.
   - Promotion to `@champion` occurs only if:
     - `challenger recall >= MIN_RECALL` (default `0.70`), **and**
     - `challenger PR-AUC >= champion PR-AUC + MIN_IMPROVEMENT` (default `0.005`), or no `@champion` exists yet.
2. **Cost-Sensitive Thresholding (`src/models/threshold.py`)**:
   - Sweeps out-of-fold validation probabilities to minimize `COST_FALSE_NEGATIVE * FN + COST_FALSE_POSITIVE * FP` (defaults: `$500` FN vs. `$50` FP), avoiding the naive `0.50` cutoff.
3. **Drift Detection (`src/monitoring/drift.py`)**:
   - Compares a rolling window of incoming `/predict` payloads (`DRIFT_WINDOW_SIZE=1000`) against `data/reference/reference.parquet` using **Population Stability Index (PSI)** and a **two-sample Kolmogorov-Smirnov (KS)** test.
   - Exposes `churn_feature_psi` and `churn_feature_ks_pvalue` to Prometheus. If `PSI > 0.20` on 3 or more features, a warning is logged and retraining is flagged.
4. **Automated Retraining (`pipelines/retrain.py`)**:
   - Idempotent pipeline triggered manually (`make retrain`), weekly via `.github/workflows/retrain.yml`, or upon drift alerts. After promotion, calls `POST /admin/reload-model` with `X-API-Key` to hot-reload the live API.

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/predict` | None | Predict churn probability, binary label, risk tier (`low`/`medium`/`high`), and top 3 contributing factors |
| `POST` | `/predict/batch` | None | Batch predictions for up to 1,000 users |
| `GET` | `/health` | None | Liveness probe |
| `GET` | `/ready` | None | Readiness probe (returns `200` only when a model is loaded) |
| `GET` | `/model-info` | None | Active model name, version, alias, training metrics, threshold, and timestamp |
| `GET` | `/metrics` | None | Prometheus exposition metrics |
| `POST` | `/admin/reload-model` | `X-API-Key` | Hot-reloads `@champion` from MLflow without restarting the server |

---

## Screenshots

### MLflow Experiment Tracking & Model Registry
![MLflow Experiments](docs/screenshots/mlflow_experiments.png)

### MLflow Logged Model Signature & Validation
![MLflow Model Schema](docs/screenshots/mlflow_model_schema.png)

### MLflow Run Metrics
![MLflow Metrics](docs/screenshots/mlflow_metrics.png)

### Grafana & FastAPI Docs *(Placeholders)*
- **Grafana MLOps & Drift Dashboard**: `docs/screenshots/grafana.png` *(capture from http://localhost:3000 after running `docker compose up --build -d` and `simulate_stream.py`)*
- **FastAPI Swagger UI**: `docs/screenshots/api_docs.png` *(capture from http://localhost:8000/docs)*

---

## Testing & Code Quality

```bash
# Lint check
ruff check src tests pipelines

# Run unit + integration tests with >= 70% coverage gate
pytest --cov=src --cov-report=term-missing --cov-fail-under=70
```

Verified locally: `ruff check` passed with 0 errors, and `pytest` passed **23/23 tests** with **71.55% coverage**.

---

## Limitations, Ethics & Future Work

- **Limitations**: Uses synthetic data by default when no CSV is present in `data/raw/`; no online feature store; single-node Docker Compose deployment.
- **Ethical Considerations**: Raw user payloads and PII are never logged; retention interventions should monitor recall/precision fairness across `plan_type` segments and keep a **human-in-the-loop** before taking account actions.
- **Future Improvements**: Feast online feature store, Kafka event streaming, per-request SHAP explanations, A/B shadow deployments, Kubernetes Helm charts, and Evidently AI drift reports.
