"""Shared FastAPI dependencies: the loaded engine / pipeline and the response cache."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from hungrezy_ml.service.core.errors import ModelUnavailableError
from hungrezy_ml.service.services.cache import ResponseCache
from hungrezy_ml.service.services.engine import RecommendationEngine
from hungrezy_ml.service.services.pipeline import RecommendationPipeline


def get_engine(request: Request) -> RecommendationEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise ModelUnavailableError("model not loaded")
    return engine


def get_pipeline(request: Request) -> RecommendationPipeline:
    get_engine(request)
    return request.app.state.pipeline


def get_cache(request: Request) -> ResponseCache:
    return request.app.state.cache


def count(request: Request, strategy: str, n: int) -> None:
    m = getattr(request.app.state, "metrics", None)
    if m is not None:
        m.recommended.labels(strategy=strategy).inc(n)


Engine = Annotated[RecommendationEngine, Depends(get_engine)]
Pipeline = Annotated[RecommendationPipeline, Depends(get_pipeline)]
Cache = Annotated[ResponseCache, Depends(get_cache)]
