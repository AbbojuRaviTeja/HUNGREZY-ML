"""GET routes for direct use and exploration (Swagger), keyed by user id or restaurant id:
per-user lists, explanations, search, cuisine pages, similar restaurants, batch inference
and pushed preferences. The backend uses /v1 and /recommendations/* instead."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from hungrezy_ml.service.api.deps import Cache, Engine, count
from hungrezy_ml.service.schemas.common import (
    BatchRequest,
    BatchResponse,
    ExplanationResponse,
    Location,
    PreferenceAck,
    PreferenceUpdate,
    RecommendationFilters,
    RecommendationResponse,
    SearchResponse,
    SimilarCuisine,
    SimilarRestaurantsResponse,
)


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

users = APIRouter(tags=["browse"])
restaurants = APIRouter(prefix="/restaurants", tags=["browse"])
cuisines = APIRouter(prefix="/cuisines", tags=["browse"])


@users.get("/users/{user_id}/recommendations", response_model=RecommendationResponse)
def recommend(user_id: str, engine: Engine, f: Filters, request: Request) -> RecommendationResponse:
    strategy, items = engine.recommend(user_id, f)
    count(request, strategy, len(items))
    return RecommendationResponse(
        user_id=user_id, strategy=strategy, model_version=engine.version, items=items
    )


@users.get(
    "/users/{user_id}/recommendations/{business_id}/explanation",
    response_model=ExplanationResponse,
)
def explain(user_id: str, business_id: str, engine: Engine, f: Filters) -> ExplanationResponse:
    return engine.explain(user_id, business_id, f)


@users.get("/search", response_model=SearchResponse)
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
    count(request, "search", len(items))
    return SearchResponse(query=q, model_version=engine.version, items=items)


@users.post("/recommendations/batch", response_model=BatchResponse)
def recommend_batch(body: BatchRequest, engine: Engine) -> BatchResponse:
    """Batch inference for many known users at once (e.g. a nightly cache warm-up)."""
    return BatchResponse(
        model_version=engine.version, results=engine.recommend_batch(body.user_ids, body.k)
    )


@users.put("/users/{user_id}/preferences", response_model=PreferenceAck)
def update_preferences(
    user_id: str, body: PreferenceUpdate, engine: Engine, cache: Cache
) -> PreferenceAck:
    ack = engine.update_preferences(user_id, body)
    cache.invalidate_user(user_id)  # cached lists for this user are now out of date
    return ack


@restaurants.get("/{business_id}/similar", response_model=SimilarRestaurantsResponse)
def similar_restaurants(
    business_id: str,
    engine: Engine,
    k: Annotated[int, Query(ge=1, le=100)] = 10,
    include_closed: bool = False,
) -> SimilarRestaurantsResponse:
    items = engine.similar_restaurants(business_id, k, include_closed)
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
    pairs = engine.similar_cuisines(cuisine_name, k)
    return [SimilarCuisine(cuisine=c, similarity=round(s, 6)) for c, s in pairs]


routers = (users, restaurants, cuisines)
