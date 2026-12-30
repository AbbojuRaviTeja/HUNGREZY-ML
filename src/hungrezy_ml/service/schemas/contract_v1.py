"""The v1 REST contract with the HUNGREZY-B backend.

The spec lives in HUNGREZY-B/src/recommendations/ml.contract.ts (Zod schemas); these
Pydantic models mirror it field for field, and tests/test_contract_v1.py checks the shapes.

App users are not Yelp users, so the model never looks a user up by id. The user's vector
is built from the profile sent with each request:
  * cuisines / price_levels / dietary  -> content-profile tokens (onboarding, cold start)
  * interactions                       -> weighted implicit feedback:
        effective weight = weight * 0.5 ** (age_days / HALF_LIFE_DAYS)   (recency decay)
        summed per restaurant; DISMISS removes the place; net weight <= 0 is ignored.
    Positive places feed an ALS fold-in, item-based CF and the content profile.
  * context (optional)                 -> where and when: location for geographic
    candidates and distance decay, radius as a hard filter, local hour for time-of-day
    relevance, diversity for MMR re-ranking. Ranking happens in the hybrid engine
    (recsys/hybrid_engine.py).

POST /v1/recommendations                      -> MlRecommendResponse
GET  /v1/restaurants/{business_id}/similar?k  -> MlRecommendResponse
GET  /health
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

InteractionType = Literal["VIEW", "CLICK", "SAVE", "UNSAVE", "DISMISS", "REVIEW"]
HALF_LIFE_DAYS = 30.0


class MlInteraction(BaseModel):
    business_id: str
    type: InteractionType
    weight: float
    timestamp: datetime


class MlProfile(BaseModel):
    cuisines: list[str] = Field(default_factory=list, max_length=50)
    price_levels: list[int] = Field(default_factory=list, max_length=4)
    dietary: list[str] = Field(default_factory=list, max_length=20)
    interactions: list[MlInteraction] = Field(default_factory=list, max_length=1000)


class MlContext(BaseModel):
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    radius_km: float | None = Field(default=None, gt=0, le=500)
    hour: int | None = Field(default=None, ge=0, le=23)  # user's local hour
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)  # 0 = pure relevance

    @model_validator(mode="after")
    def _location_is_whole(self) -> MlContext:
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be given together")
        if self.radius_km is not None and self.latitude is None:
            raise ValueError("radius_km needs a location")
        return self

    @property
    def location(self) -> tuple[float, float] | None:
        if self.latitude is None or self.longitude is None:
            return None
        return (self.latitude, self.longitude)


class MlRecommendRequest(BaseModel):
    user_id: str
    k: int = Field(gt=0, le=500)
    profile: MlProfile
    exclude_business_ids: list[str] = Field(default_factory=list, max_length=5000)
    context: MlContext | None = None  # optional: older backends do not send it


class MlItem(BaseModel):
    business_id: str
    score: float
    reason: str | None = None
    # Candidate source that contributed most: content, collaborative, matrix_factorization,
    # popularity, geographic, or similarity (item-to-item). Optional for older clients.
    source: str | None = None


class MlRecommendResponse(BaseModel):
    model_version: str
    items: list[MlItem]


def decayed_weights(
    interactions: list[MlInteraction], now: datetime | None = None
) -> tuple[dict[str, float], set[str]]:
    """Net recency-weighted signal per business, plus the set of dismissed businesses."""
    now = now or datetime.now(UTC)
    net: dict[str, float] = {}
    dismissed: set[str] = set()
    for it in interactions:
        if it.type == "DISMISS":
            dismissed.add(it.business_id)
            continue
        ts = it.timestamp if it.timestamp.tzinfo else it.timestamp.replace(tzinfo=UTC)
        age_days = max((now - ts).total_seconds() / 86400.0, 0.0)  # future -> age 0
        net[it.business_id] = net.get(it.business_id, 0.0) + it.weight * 0.5 ** (
            age_days / HALF_LIFE_DAYS
        )
    positives = {b: w for b, w in net.items() if w > 0 and b not in dismissed}
    return positives, dismissed
