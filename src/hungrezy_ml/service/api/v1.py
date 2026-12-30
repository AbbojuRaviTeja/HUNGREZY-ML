"""The v1 contract with HUNGREZY-B (src/recommendations/ml.contract.ts is the spec)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request

from hungrezy_ml.service.api.deps import Engine, count
from hungrezy_ml.service.schemas.common import ExplanationResponse
from hungrezy_ml.service.schemas.contract_v1 import MlItem, MlRecommendRequest, MlRecommendResponse

router = APIRouter(prefix="/v1", tags=["v1 backend contract"])


@router.post("/recommendations", response_model=MlRecommendResponse)
def v1_recommend(body: MlRecommendRequest, engine: Engine, request: Request) -> MlRecommendResponse:
    rows = engine.recommend_profile(body)
    count(request, "v1", len(rows))
    return MlRecommendResponse(
        model_version=engine.version,
        items=[MlItem(business_id=b, score=s, reason=r, source=src) for b, s, r, src in rows],
    )


@router.get("/restaurants/{business_id}/similar", response_model=MlRecommendResponse)
def v1_similar(
    business_id: str, engine: Engine, k: Annotated[int, Query(ge=1, le=500)] = 20
) -> MlRecommendResponse:
    rows = engine.similar_ids(business_id, k)  # unknown id -> 404 via the error handler
    return MlRecommendResponse(
        model_version=engine.version,
        items=[MlItem(business_id=b, score=s, reason=r, source=src) for b, s, r, src in rows],
    )


@router.post("/restaurants/{business_id}/explanation", response_model=ExplanationResponse)
def v1_explain(business_id: str, body: MlRecommendRequest, engine: Engine) -> ExplanationResponse:
    """Why `business_id` suits the profile in the body (same fold-in as /v1/recommendations)."""
    return engine.explain_profile(body, business_id)
