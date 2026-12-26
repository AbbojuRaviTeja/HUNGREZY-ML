"""Pydantic request/response contracts. Validation happens here, at the edge of the service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Strategy = Literal["personalized", "preferences", "popular"]
ReasonKind = Literal["liked_similar", "cuisine", "distance", "time_of_day", "quality", "aspect"]


class Location(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    radius_km: float = Field(default=10.0, gt=0, le=500)


class RecommendationFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int = Field(default=10, ge=1, le=100)
    location: Location | None = None
    max_price: int | None = Field(default=None, ge=1, le=4)
    cuisines: list[str] = Field(default_factory=list, max_length=20)
    include_closed: bool = False
    exclude_business_ids: list[str] = Field(default_factory=list, max_length=500)
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    hour: int | None = Field(default=None, ge=0, le=23)  # local hour, for time-of-day relevance


class RecommendedRestaurant(BaseModel):
    business_id: str
    name: str | None
    city: str | None
    score: float
    cuisines: list[str]
    price_range: int | None
    stars: float | None
    distance_km: float | None = None
    reasons: list[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    user_id: str
    strategy: Strategy
    model_version: str
    items: list[RecommendedRestaurant]


class SearchResponse(BaseModel):
    query: str
    model_version: str
    items: list[RecommendedRestaurant]


class ExplanationReason(BaseModel):
    kind: ReasonKind
    text: str
    weight: float | None = None  # share of the collaborative score, for liked_similar
    business_id: str | None = None  # the past restaurant, for liked_similar


class ExplanationResponse(BaseModel):
    business_id: str
    model_version: str
    als_score: float | None  # exact sum of all collaborative contributions
    reasons: list[ExplanationReason]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_ids: list[str] = Field(min_length=1, max_length=1000)
    k: int = Field(default=10, ge=1, le=100)


class BatchResponse(BaseModel):
    model_version: str
    results: dict[str, list[str]]


class PreferenceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cuisines: list[str] = Field(default_factory=list, max_length=20)
    price_range: int | None = Field(default=None, ge=1, le=4)
    liked_business_ids: list[str] = Field(default_factory=list, max_length=200)

    @field_validator("cuisines")
    @classmethod
    def _strip(cls, v: list[str]) -> list[str]:
        out = [c.strip() for c in v if c and c.strip()]
        if any(len(c) > 64 for c in out):
            raise ValueError("cuisine names must be at most 64 characters")
        return out


class PreferenceAck(BaseModel):
    user_id: str
    cuisines: list[str]
    price_range: int | None
    liked_business_ids: list[str]
    unknown_business_ids: list[str]


class SimilarRestaurantsResponse(BaseModel):
    business_id: str
    model_version: str
    items: list[RecommendedRestaurant]


class SimilarCuisine(BaseModel):
    cuisine: str
    similarity: float


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    ready: bool
    model_version: str | None
