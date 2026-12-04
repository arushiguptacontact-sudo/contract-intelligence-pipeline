# syntax=docker/dockerfile:1.7
# Slim API image for Cloud Run. Docling (torch, ~2 GB) is opt-in:
#   docker build --build-arg WITH_DOCLING=1 -t contractiq:docling .
FROM python:3.12-slim AS base
ARG WITH_DOCLING=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    CIQ_DB_PATH=/tmp/contractiq.duckdb PORT=8080
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first for layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN EXTRAS="tracing,llamaparse"; \
    if [ "$WITH_DOCLING" = "1" ]; then EXTRAS="$EXTRAS,docling"; \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/*; fi; \
    uv pip install --system --no-cache ".[${EXTRAS}]"

# Benchmark results (read-only snapshot) power GET /metrics.
COPY data/results.duckdb ./data/results.duckdb

RUN useradd -m -u 10001 app && chown -R app /app
USER app
EXPOSE 8080
CMD ["sh", "-c", "uvicorn contractiq.api.main:app --host 0.0.0.0 --port ${PORT} --workers 2"]
