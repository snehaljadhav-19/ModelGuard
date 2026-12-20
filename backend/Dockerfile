FROM python:3.12.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Create non-root user
RUN useradd --create-home --shell /bin/bash modelguard

WORKDIR /app/backend

# Install pinned dependencies reproducibly
COPY backend/requirements.lock /app/backend/requirements.lock
RUN pip install --upgrade pip && pip install -r requirements.lock

# Copy application code and Alembic config
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/alembic /app/backend/alembic
COPY backend/app /app/backend/app
COPY backend/pyproject.toml /app/backend/pyproject.toml

RUN mkdir -p /app/backend/data/mlruns /app/backend/data/artifacts /app/backend/data/raw && \
    chown -R modelguard:modelguard /app

USER modelguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')" || exit 1

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
