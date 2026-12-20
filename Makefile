.PHONY: install data validate train serve test lint up down retrain simulate

PYTHON := python

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m src.data.generate_data

validate:
	$(PYTHON) -m src.data.validate

train:
	$(PYTHON) -m src.models.train

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest --cov=src --cov-report=term-missing --cov-fail-under=70

lint:
	ruff check src tests pipelines

up:
	docker compose up --build -d

down:
	docker compose down

retrain:
	$(PYTHON) -m pipelines.retrain

simulate:
	$(PYTHON) -m src.simulate_stream --rps 5 --duration 60
