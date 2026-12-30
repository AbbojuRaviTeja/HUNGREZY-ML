"""POST /recommendations/*: the inference API.

    personalized   the production ranker, with cold-start routing (new / sparse / known user)
    hybrid         the weighted blend of every source
    content        content-based only (needs a history, cuisines or dietary tokens)
    collaborative  item-KNN + matrix factorisation only (needs a history)
    similar        restaurants like a given one
    explain        why a restaurant suits (or does not suit) a request

Single-source modes return `strategy: "unavailable"` with no items when their model cannot
score the user, instead of quietly substituting another model.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from hungrezy_ml.service.api.deps import Cache, Pipeline, count
from hungrezy_ml.service.schemas.recommendations import (
    ExplainRequest,
    ExplainResult,
    RecommendationRequest,
    RecommendationResult,
    SimilarRequest,
)

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


def _run(request: Request, pipeline, cache, body, mode: str, user_id: str) -> RecommendationResult:
    key = cache.key(pipeline.engine.version, mode, user_id, body.model_dump(mode="json"))
    hit = cache.get(key)
    if hit is not None:
        return RecommendationResult(**hit, cached=True)
    result = (
        pipeline.similar(body) if mode == "similar" else pipeline.recommend(body, mode)  # type: ignore[arg-type]
    )
    cache.set(key, result.model_dump(mode="json", exclude={"cached"}))
    count(request, result.strategy, len(result.items))
    return result


@router.post("/personalized", response_model=RecommendationResult)
def personalized(
    body: RecommendationRequest, pipeline: Pipeline, cache: Cache, request: Request
) -> RecommendationResult:
    return _run(request, pipeline, cache, body, "personalized", body.user_id)


@router.post("/hybrid", response_model=RecommendationResult)
def hybrid(
    body: RecommendationRequest, pipeline: Pipeline, cache: Cache, request: Request
) -> RecommendationResult:
    return _run(request, pipeline, cache, body, "hybrid", body.user_id)


@router.post("/content", response_model=RecommendationResult)
def content(
    body: RecommendationRequest, pipeline: Pipeline, cache: Cache, request: Request
) -> RecommendationResult:
    return _run(request, pipeline, cache, body, "content", body.user_id)


@router.post("/collaborative", response_model=RecommendationResult)
def collaborative(
    body: RecommendationRequest, pipeline: Pipeline, cache: Cache, request: Request
) -> RecommendationResult:
    return _run(request, pipeline, cache, body, "collaborative", body.user_id)


@router.post("/similar", response_model=RecommendationResult)
def similar(
    body: SimilarRequest, pipeline: Pipeline, cache: Cache, request: Request
) -> RecommendationResult:
    return _run(request, pipeline, cache, body, "similar", "_item:" + body.restaurant_id)


@router.post("/explain", response_model=ExplainResult)
def explain(body: ExplainRequest, pipeline: Pipeline) -> ExplainResult:
    return pipeline.explain(body)
