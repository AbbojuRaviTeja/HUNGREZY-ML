# HUNGREZY ML service image (FastAPI). Multi-stage: dependencies resolve from uv.lock in
# a builder stage; the runtime stage holds only the virtualenv and the source code.
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
# Dependencies first (cached layer), project code second.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-group notebooks --no-group tracking --no-install-project
COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev --no-group notebooks --no-group tracking

FROM python:3.12-slim
# libgomp: OpenMP runtime needed by LightGBM and implicit.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/src /app/src
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HUNGREZY_ROOT=/app HUNGREZY_MODEL_DIR=/models \
    OPENBLAS_NUM_THREADS=1 HUNGREZY_ENV=production HUNGREZY_LOG_JSON=true
# HUNGREZY_SERVICE_TOKEN must be supplied at run time (docker run -e ...); production refuses
# to start without it. Set HUNGREZY_REDIS_URL to share the response cache between replicas.
WORKDIR /app
RUN touch /app/pyproject.toml && mkdir -p /models && chown app /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "hungrezy_ml.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
