"""Liveness, readiness and model status.

GET  /health          the process is up (no model needed); for liveness probes
GET  /ready           a model is loaded and warmed up; for readiness probes / load balancers
GET  /models/status   which version serves, every version on disk and why any was rejected,
                      cache backend and hit rate. No weights, parameters or user data.
POST /models/reload   re-run version selection (e.g. after a new bundle was copied in),
                      swap atomically, clear the response cache
GET  /model           short metadata of the loaded bundle (kept for older clients)
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from hungrezy_ml.service.api.deps import Engine
from hungrezy_ml.service.schemas.common import HealthResponse, ReadyResponse
from hungrezy_ml.service.schemas.recommendations import PUBLIC_SOURCE, ModelStatus, VersionStatus

router = APIRouter(tags=["health and models"])

SAFE_METADATA = (
    "version",
    "created_at",
    "bundle_format",
    "package_version",
    "n_users",
    "n_items",
    "n_interactions",
    "dataset_fingerprint",
)


@router.get("/health", response_model=HealthResponse)
def liveness() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse)
def readiness(request: Request) -> ReadyResponse:
    engine = getattr(request.app.state, "engine", None)
    return ReadyResponse(ready=engine is not None, model_version=engine.version if engine else None)


def model_status(request: Request) -> ModelStatus:
    state = request.app.state
    engine = getattr(state, "engine", None)
    load = getattr(state, "load_result", None)
    registry = getattr(state, "registry", None)
    available = registry.versions() if registry is not None else []
    cache = state.cache
    m = state.metrics
    counts = m.cache_counts()
    b = engine.bundle if engine is not None else None
    return ModelStatus(
        loaded=engine is not None,
        ready=engine is not None,
        model_version=engine.version if engine else None,
        created_at=b.created_at if b else None,
        loaded_at=load.loaded_at if load else None,
        load_seconds=load.load_seconds if load else None,
        warmup_seconds=getattr(state, "warmup_seconds", None),
        pinned_version=registry.pinned if registry is not None else None,
        n_restaurants=b.n_items if b else None,
        n_users=b.n_users if b else None,
        sources=[PUBLIC_SOURCE[n] for n in engine.scorers if n in PUBLIC_SOURCE] if engine else [],
        production_ranker=(b.params or {}).get("production_ranker", "hybrid") if b else None,
        dataset_fingerprint=b.dataset_fingerprint if b else None,
        available_versions=[VersionStatus(**vars(v)) for v in available],
        rejected_versions=[VersionStatus(**vars(v)) for v in (load.rejected if load else [])],
        cache={
            "backend": cache.kind,
            "ttl_s": cache.ttl,
            "hits": counts["hit"],
            "misses": counts["miss"],
            "errors": counts["error"],
            "hit_rate": m.cache_hit_rate(),
        },
    )


@router.get("/models/status", response_model=ModelStatus)
def status(request: Request) -> ModelStatus:
    return model_status(request)


@router.post("/models/reload", response_model=ModelStatus)
def reload(request: Request) -> ModelStatus:
    request.app.state.reload()
    return model_status(request)


@router.get("/model")
def model_info(engine: Engine) -> dict:
    meta = engine.bundle.metadata()
    return {k: meta.get(k) for k in SAFE_METADATA}
