"""Application factory: settings, model loading, middleware and routes.

Startup (lifespan):
    1. settings from the environment (core/config.py); invalid settings stop the process
    2. the model registry picks a version (pinned or newest compatible), checks integrity
       and data (model_registry/), and the engine is built from it
    3. warm-up: a few representative requests run once, so the first real request does not
       pay for lazy initialisation (BLAS threads, sparse-matrix conversions, page faults)
    4. no usable model -> the service still starts: /health is up, /ready says false and
       model routes answer 503, so orchestrators can tell "alive" from "able to serve"

Run:  uv run uvicorn hungrezy_ml.service.app:app --port 8000      (Swagger at /docs)
"""

from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from hungrezy_ml import __version__
from hungrezy_ml.config import get_paths
from hungrezy_ml.service.api import browse, health, recommendations, v1
from hungrezy_ml.service.core import errors, middleware
from hungrezy_ml.service.core.config import Settings
from hungrezy_ml.service.core.logging import configure as configure_logging
from hungrezy_ml.service.model_registry.registry import LoadResult, ModelRegistry
from hungrezy_ml.service.monitoring.metrics import install as install_metrics
from hungrezy_ml.service.schemas.recommendations import GeoPoint, RecommendationRequest
from hungrezy_ml.service.services.cache import build_cache
from hungrezy_ml.service.services.engine import RecommendationEngine
from hungrezy_ml.service.services.pipeline import RecommendationPipeline

log = logging.getLogger("hungrezy.service")

DESCRIPTION = """
Restaurant recommendations for HUNGREZY: candidate generation from content, collaborative
filtering, matrix factorisation, popularity and geography; a tuned weighted blend; MMR
diversity; cold-start strategies for new users and new restaurants.

Internal service: send `Authorization: Bearer <HUNGREZY_SERVICE_TOKEN>` when a token is
configured. Errors have the shape `{"error": {"code", "message", "request_id"}}`.
"""


def warm_up(engine: RecommendationEngine, pipeline: RecommendationPipeline) -> float:
    """Exercise each ranker once (new user, known user, located user). Returns seconds."""
    start = time.perf_counter()
    c = engine.catalog
    located = None
    for i in range(len(c)):
        if c.lat[i] == c.lat[i]:  # first restaurant with coordinates
            located = GeoPoint(latitude=float(c.lat[i]), longitude=float(c.lon[i]))
            break
    known = engine.bundle.user_ids[0] if engine.bundle.user_ids else "warmup"
    for user_id, loc in (("warmup-new-user", None), (str(known), None), ("warmup", located)):
        req = RecommendationRequest(user_id=_safe_id(user_id), k=10, location=loc)
        for mode in ("personalized", "content", "collaborative"):
            pipeline.recommend(req, mode)  # type: ignore[arg-type]
    return round(time.perf_counter() - start, 3)


def _safe_id(user_id: str) -> str:
    return user_id if re.fullmatch(r"[A-Za-z0-9_\-:.@]{1,128}", user_id) else "warmup"


def create_app(
    engine: RecommendationEngine | None = None,
    model_dir: Path | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """`engine` injects a ready engine (tests); otherwise the registry loads one from
    `model_dir` / HUNGREZY_MODEL_DIR."""
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.auth_enabled:
            log.warning("HUNGREZY_SERVICE_TOKEN is not set: internal auth is OFF")
        if engine is not None:
            install_engine(engine, None)
        else:
            d = model_dir or settings.model_dir or get_paths().models
            app.state.registry = ModelRegistry(Path(d), pinned=settings.model_version)
            load_from_registry()
        yield

    app = FastAPI(
        title="HUNGREZY ML service",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    metrics = install_metrics(app)
    app.state.settings = settings
    app.state.cache = build_cache(
        settings.cache_ttl_s, settings.cache_max_entries, settings.redis_url, metrics
    )
    app.state.engine = None
    app.state.pipeline = None
    app.state.registry = None
    app.state.load_result = None
    app.state.warmup_seconds = None
    swap_lock = threading.Lock()

    def install_engine(new: RecommendationEngine | None, result: LoadResult | None) -> None:
        pipeline = RecommendationPipeline(new, metrics) if new is not None else None
        warm = None
        if new is not None and settings.warmup:
            warm = warm_up(new, pipeline)
            metrics.warmup_seconds.set(warm)
        with swap_lock:  # readers see the old engine or the new one, never a mix
            app.state.engine, app.state.pipeline = new, pipeline
            app.state.load_result, app.state.warmup_seconds = result, warm
        app.state.cache.clear()
        metrics.set_model(new.version if new is not None else None)

    def load_from_registry() -> None:
        registry: ModelRegistry = app.state.registry
        result = registry.load()
        if result.rejected:
            metrics.model_loads.labels("rejected").inc(len(result.rejected))
        if result.bundle is None:
            metrics.model_loads.labels("missing").inc()
            log.warning(
                "no usable model bundle; serving health endpoints only",
                extra={"model_dir": str(registry.models_dir)},
            )
            install_engine(None, result)
            return
        metrics.model_loads.labels("loaded").inc()
        install_engine(RecommendationEngine(result.bundle), result)
        log.info(
            "model loaded",
            extra={
                "version": result.bundle.version,
                "load_seconds": result.load_seconds,
                "warmup_seconds": app.state.warmup_seconds,
            },
        )

    def reload() -> None:
        if app.state.registry is None:  # an injected engine: nothing to reload from
            return
        load_from_registry()

    app.state.reload = reload
    errors.install(app)
    middleware.install(app, settings)
    app.include_router(health.router)
    app.include_router(recommendations.router)
    app.include_router(v1.router)
    for r in browse.routers:
        app.include_router(r)

    def openapi() -> dict:
        if app.openapi_schema is None:
            schema = get_openapi(
                title=app.title,
                version=app.version,
                description=app.description,
                routes=app.routes,
            )
            schema.setdefault("components", {})["securitySchemes"] = {
                "ServiceToken": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "HUNGREZY_SERVICE_TOKEN (when configured)",
                }
            }
            schema["security"] = [{"ServiceToken": []}]
            for path in ("/health", "/ready"):
                for op in schema["paths"].get(path, {}).values():
                    op["security"] = []  # probes need no token
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
    return app


def _default_app() -> FastAPI:
    return create_app()


app = _default_app()
