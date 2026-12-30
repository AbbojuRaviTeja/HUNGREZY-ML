"""FastAPI recommendation service (inference only; training is offline).

Packages: api (routes), schemas (request/response contracts), services (engine, staged
pipeline, response cache), recommenders (candidate sources), ranking (rankers per mode),
model_registry (bundles, version selection, compatibility and data validation), repositories
(catalogue and stored preferences), core (settings, auth, rate limiting, errors, logging,
middleware), monitoring (Prometheus metrics). Design: docs/api.md. Run:
    uv run uvicorn hungrezy_ml.service.app:app --port 8000
"""
