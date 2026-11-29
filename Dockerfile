# One image for both services (API and chat UI); docker-compose.yml chooses the command.
FROM python:3.12-slim

# uv: fast dependency installer
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    UNSTRUCTURED_DISABLE_NOTICE=1

WORKDIR /app

# Dependencies first (cached layer; only rebuilt when requirements-docker.txt changes)
COPY requirements-docker.txt .
RUN uv pip install --system --no-cache -r requirements-docker.txt

# Pre-download the FlashRank model so the first request is not slow
RUN python -c "from flashrank import Ranker; Ranker(cache_dir='/tmp/flashrank')" && chmod -R 777 /tmp/flashrank

# Application code
COPY app/ ./app/
COPY ui/ ./ui/

# Run as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

# Default: the API. The UI service overrides this command in docker-compose.yml.
# Listens on $PORT when the platform provides one (e.g. Render), otherwise on 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
