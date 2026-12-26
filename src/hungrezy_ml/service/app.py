"""HTTP layer. Thin: validates input (Pydantic), calls the engine, maps errors to status codes.

Model loading: at startup the app loads the newest bundle in HUNGREZY_MODEL_DIR (default
<project>/models). If none is found the app still starts, and /ready reports not-ready
(503 on model endpoints), so orchestrators can tell "alive" from "able to serve".
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request

from hungrezy_ml.config import get_paths
from hungrezy_ml.service.bundle import latest_version, load_bundle
from hungrezy_ml.service.contract_v1 import MlItem, MlRecommendRequest, MlRecommendResponse
from hungrezy_ml.service.engine import RecommendationEngine, UnknownRestaurantError
from hungrezy_ml.service.metrics import install as install_metrics
from hungrezy_ml.service.schemas import (
    BatchRequest,
    BatchResponse,
    ExplanationResponse,
    HealthResponse,
    Location,
    PreferenceAck,
    PreferenceUpdate,
    ReadyResponse,
    RecommendationFilters,
    RecommendationResponse,
    SearchResponse,
    SimilarCuisine,
    SimilarRestaurantsResponse,
)

log = logging.getLogger("hungrezy.service")


def get_engine(request: Request) -> RecommendationEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return engine


Engine = Annotated[RecommendationEngine, Depends(get_engine)]


def filters_from_query(
    k: Annotated[int, Query(ge=1, le=100)] = 10,
    lat: Annotated[float | None, Query(ge=-90, le=90)] = None,
    lon: Annotated[float | None, Query(ge=-180, le=180)] = None,
    radius_km: Annotated[float, Query(gt=0, le=500)] = 10.0,
    max_price: Annotated[int | None, Query(ge=1, le=4)] = None,
    cuisine: Annotated[list[str] | None, Query(max_length=20)] = None,
    include_closed: bool = False,
    exclude: Annotated[list[str] | None, Query(max_length=500)] = None,
    diversity: Annotated[float, Query(ge=0, le=1)] = 0.0,
    hour: Annotated[int | None, Query(ge=0, le=23)] = None,
) -> RecommendationFilters:
    if (lat is None) != (lon is None):
        raise HTTPException(status_code=422, detail="lat and lon must be given together")
    loc = Location(latitude=lat, longitude=lon, radius_km=radius_km) if lat is not None else None
    return RecommendationFilters(
        k=k,
        location=loc,
        max_price=max_price,
        cuisines=cuisine or [],
        include_closed=include_closed,
        exclude_business_ids=exclude or [],
        diversity=diversity,
        hour=hour,
    )


Filters = Annotated[RecommendationFilters, Depends(filters_from_query)]


def _count(request: Request, strategy: str, n: int) -> None:
    m = getattr(request.app.state, "metrics", None)
    if m is not None:
        m.recommended.labels(strategy=strategy).inc(n)


health = APIRouter(tags=["health"])
recs = APIRouter(tags=["recommendations"])
restaurants = APIRouter(prefix="/restaurants", tags=["restaurants"])
cuisines = APIRouter(prefix="/cuisines", tags=["cuisines"])
v1 = APIRouter(prefix="/v1", tags=["v1 backend contract"])


@v1.post("/recommendations", response_model=MlRecommendResponse)
def v1_recommend(body: MlRecommendRequest, engine: Engine, request: Request) -> MlRecommendResponse:
    rows = engine.recommend_profile(body)
    _count(request, "v1", len(rows))
    return MlRecommendResponse(
        model_version=engine.version,
        items=[MlItem(business_id=b, score=s, reason=r) for b, s, r in rows],
    )


@v1.get("/restaurants/{business_id}/similar", response_model=MlRecommendResponse)
def v1_similar(
    business_id: str, engine: Engine, k: Annotated[int, Query(ge=1, le=500)] = 20
) -> MlRecommendResponse:
    try:
        rows = engine.similar_ids(business_id, k)
    except UnknownRestaurantError:
        raise HTTPException(status_code=404, detail="unknown restaurant") from None
    return MlRecommendResponse(
        model_version=engine.version,
        items=[MlItem(business_id=b, score=s, reason=r) for b, s, r in rows],
    )


@v1.post("/restaurants/{business_id}/explanation", response_model=ExplanationResponse)
def v1_explain(business_id: str, body: MlRecommendRequest, engine: Engine) -> ExplanationResponse:
    """Why `business_id` suits the profile in the body (same fold-in as /v1/recommendations)."""
    try:
        return engine.explain_profile(body, business_id)
    except UnknownRestaurantError:
        raise HTTPException(status_code=404, detail="unknown restaurant") from None


@health.get("/health", response_model=HealthResponse)
def liveness() -> HealthResponse:
    return HealthResponse(status="ok")


@health.get("/ready", response_model=ReadyResponse)
def readiness(request: Request) -> ReadyResponse:
    engine = getattr(request.app.state, "engine", None)
    return ReadyResponse(ready=engine is not None, model_version=engine.version if engine else None)


@health.get("/model")
def model_info(engine: Engine) -> dict:
    return engine.bundle.metadata()


@recs.get("/users/{user_id}/recommendations", response_model=RecommendationResponse)
def recommend(user_id: str, engine: Engine, f: Filters, request: Request) -> RecommendationResponse:
    strategy, items = engine.recommend(user_id, f)
    _count(request, strategy, len(items))
    return RecommendationResponse(
        user_id=user_id, strategy=strategy, model_version=engine.version, items=items
    )


@recs.get(
    "/users/{user_id}/recommendations/{business_id}/explanation",
    response_model=ExplanationResponse,
)
def explain(user_id: str, business_id: str, engine: Engine, f: Filters) -> ExplanationResponse:
    try:
        return engine.explain(user_id, business_id, f)
    except UnknownRestaurantError:
        raise HTTPException(status_code=404, detail="unknown restaurant") from None


@recs.get("/search", response_model=SearchResponse)
def search(
    q: Annotated[str, Query(min_length=1, max_length=200)],
    engine: Engine,
    f: Filters,
    request: Request,
) -> SearchResponse:
    if not q.strip():
        raise HTTPException(status_code=422, detail="q is blank")
    try:
        items = engine.search(q, f)
    except RuntimeError as e:
        raise HTTPException(status_code=501, detail=str(e)) from None
    _count(request, "search", len(items))
    return SearchResponse(query=q, model_version=engine.version, items=items)


@recs.post("/recommendations/batch", response_model=BatchResponse)
def recommend_batch(body: BatchRequest, engine: Engine) -> BatchResponse:
    return BatchResponse(
        model_version=engine.version, results=engine.recommend_batch(body.user_ids, body.k)
    )


@recs.put("/users/{user_id}/preferences", response_model=PreferenceAck)
def update_preferences(user_id: str, body: PreferenceUpdate, engine: Engine) -> PreferenceAck:
    return engine.update_preferences(user_id, body)


@restaurants.get("/{business_id}/similar", response_model=SimilarRestaurantsResponse)
def similar_restaurants(
    business_id: str,
    engine: Engine,
    k: Annotated[int, Query(ge=1, le=100)] = 10,
    include_closed: bool = False,
) -> SimilarRestaurantsResponse:
    try:
        items = engine.similar_restaurants(business_id, k, include_closed)
    except UnknownRestaurantError:
        raise HTTPException(status_code=404, detail="unknown restaurant") from None
    return SimilarRestaurantsResponse(
        business_id=business_id, model_version=engine.version, items=items
    )


@cuisines.get("/{cuisine_name}/restaurants", response_model=RecommendationResponse)
def cuisine_restaurants(cuisine_name: str, engine: Engine, f: Filters) -> RecommendationResponse:
    items = engine.cuisine_restaurants(cuisine_name, f)
    return RecommendationResponse(
        user_id="", strategy="popular", model_version=engine.version, items=items
    )


@cuisines.get("/{cuisine_name}/similar", response_model=list[SimilarCuisine])
def similar_cuisines(
    cuisine_name: str, engine: Engine, k: Annotated[int, Query(ge=1, le=50)] = 10
) -> list[SimilarCuisine]:
    try:
        pairs = engine.similar_cuisines(cuisine_name, k)
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown cuisine") from None
    return [SimilarCuisine(cuisine=c, similarity=round(s, 6)) for c, s in pairs]


def create_app(
    engine: RecommendationEngine | None = None, model_dir: Path | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is not None:
            app.state.engine = engine
        else:
            d = model_dir or Path(os.environ.get("HUNGREZY_MODEL_DIR", get_paths().models))
            try:
                app.state.engine = RecommendationEngine(load_bundle(latest_version(d)))
                log.info("loaded model %s", app.state.engine.version)
            except FileNotFoundError:
                app.state.engine = None
                log.warning("no model bundle in %s; serving health endpoints only", d)
        app.state.metrics.set_model(app.state.engine.version if app.state.engine else None)
        yield

    app = FastAPI(title="HUNGREZY ML service", version="0.1.0", lifespan=lifespan)
    install_metrics(app)
    for r in (health, v1, recs, restaurants, cuisines):
        app.include_router(r)
    return app


app = create_app()
