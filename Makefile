UV_RUN := PYTHONHASHSEED=0 PYTHONPATH=$(CURDIR) uv run

.PHONY: help demo install generate-data train score pipeline check-drift mlflow-ui lint format test serve docker-up docker-down
.DEFAULT_GOAL := help

help:  ## Affiche les commandes disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

demo:  ## Tout sans Docker (données et modèle si besoin) et ouvre le tableau de bord
	$(UV_RUN) python -m src.demarrer

install:  ## Installe les dépendances
	uv sync --frozen

generate-data:  ## Génère le dataset (météo réelle versionnée + simulation des machines --> DuckDB)
	$(UV_RUN) python -m src.simulation

train:  ## Entraîne le LightGBM et l'enregistre (@champion si le gain net en validation ne baisse pas)
	$(UV_RUN) python -m src.train

score:  ## Score les 60 derniers jours avec le @champion --> table predictions
	$(UV_RUN) python -m src.modele

pipeline: generate-data train score  ## Données, entraînement et scoring

check-drift:  ## Performance réelle des 60 derniers jours et dérive des capteurs (même saison)
	$(UV_RUN) python -m src.drift

mlflow-ui:  ## Interface MLflow (runs, registre, @champion) sur http://localhost:5050
	uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5050

lint:  ## Style et types (ruff + mypy)
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .
	$(UV_RUN) mypy src app

format:  ## Formate le code (ruff)
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --fix .

test:  ## Tests avec couverture
	$(UV_RUN) pytest tests/ --cov=src --cov=app --cov-report=term-missing

serve:  ## API et tableau de bord sur http://localhost:8000
	$(UV_RUN) uvicorn app.main:app --reload --reload-dir app --reload-dir src --reload-dir web --port 8000

docker-up:  ## Tout le projet dans Docker, tableau de bord sur http://localhost:8000
	docker compose up --build -d --wait

docker-down:  ## Arrête le conteneur (données et registre restent dans le volume)
	docker compose down
