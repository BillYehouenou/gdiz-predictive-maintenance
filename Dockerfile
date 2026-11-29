# Image du projet : au démarrage, données, entraînement et scoring s'ils manquent (volume data/), puis l'API
FROM python:3.11-slim

WORKDIR /app

# curl : healthcheck de docker-compose ; libgomp1 : OpenMP, requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /bin/

# Dépendances de production seules, avant le code pour profiter du cache Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY . .

# data/ appartient à appuser : le volume des données en hérite à sa création
RUN mkdir -p data && useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD .venv/bin/python -m src.demarrer --preparer && exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
