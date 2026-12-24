# syntax=docker/dockerfile:1.7
# Slim API image for Cloud Run. Docling (torch, ~2 GB) is opt-in:
#   docker build --build-arg WITH_DOCLING=1 -t contractiq:docling .
FROM python:3.12-slim AS base
ARG WITH_DOCLING=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    CIQ_DATA_DIR=/app/data CIQ_CACHE_DIR=/app/var/cache \
    CIQ_DB_PATH=/app/var/contractiq.duckdb PORT=8080
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first for layer caching.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN EXTRAS="tracing,llamaparse"; \
    if [ "$WITH_DOCLING" = "1" ]; then EXTRAS="$EXTRAS,docling"; \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/*; fi; \
    uv pip install --system --no-cache ".[${EXTRAS}]"

# Benchmark results (read-only snapshot) power GET /metrics. The trailing * makes the file optional:
# it isn't in git, so a fresh clone builds without it and /metrics is empty.
COPY data/selection.csv data/results.duckdb* ./data/

# Fail the build, not the first request, if the installed package can't find its data.
RUN python -c "from contractiq.config import get_settings as g; assert (g().data_dir / 'selection.csv').exists()"

# /app/var holds uploads' results; mount a volume there to keep them between containers.
RUN useradd -m -u 10001 app && mkdir -p /app/var && chown -R app /app/var
USER app
EXPOSE 8080
# One worker: DuckDB allows a single writing process. Requests still run concurrently (threads).
CMD ["sh", "-c", "exec uvicorn contractiq.api.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
