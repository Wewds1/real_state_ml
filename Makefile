.PHONY: help install-deps train-model start-api test clean docker-build docker-run

help:
	@echo "Real Estate ML Project - Available Commands"
	@echo "==========================================="
	@echo "make install-deps    - Install Python dependencies"
	@echo "make train-model     - Process data and train model"
	@echo "make start-api       - Start FastAPI server (port 7000)"
	@echo "make test           - Run unit and integration tests"
	@echo "make clean          - Remove __pycache__ and .pytest_cache"
	@echo "make docker-build   - Build Docker image"
	@echo "make docker-run     - Run Docker container"
	@echo "make docker-compose - Run with Docker Compose"

install-deps:
	pip install -r requirements.txt

train-model:
	python scripts/process_data.py
	python scripts/train_model.py

start-api:
	python -m uvicorn src.api:app --host 0.0.0.0 --port 7000 --reload

test:
	python -m pytest tests/ -v --tb=short

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

docker-build:
	docker build -t real-estate-ml:latest .

docker-run: docker-build
	docker run -p 7000:7000 real-estate-ml:latest

docker-compose:
	docker-compose up -d

.PHONY: format lint
format:
	autopep8 --in-place --aggressive -r src/ tests/ scripts/

lint:
	pylint src/ tests/ scripts/ || true
