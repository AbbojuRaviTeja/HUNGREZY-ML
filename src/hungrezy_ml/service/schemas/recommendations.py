"""Request / response schemas of the /recommendations/* and /models/* routes.

Validation happens here, at the edge:
    user id         1-128 chars of [A-Za-z0-9_-:.@] (app ids, Yelp ids, UUIDs; nothing that
                    could smuggle a path or a script)
    restaurant ids  1-64 chars of [A-Za-z0-9_-] (Yelp business ids are 22 such chars)
    location        latitude -90..90 and longitude -180..180, given together
    radius_km       0 < r <= 500, and only with a location
    price_range     1 <= min <= max <= 4
    cuisines        at most 20 names of 1-64 characters, whitespace trimmed
    k               1..100
    exclusions      at most 1000 restaurant ids
Unknown fields are rejected (`extra="forbid"`), so a typo in a field name is an error
instead of a silently ignored filter.

Responses carry restaurant ids, score, rank, the source that brought the restaurant in,
explanation features (normalised 0..1 component scores) and the model version. They never
carry the blend's weights, model parameters or anything about other users.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

UserId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_\-:.@]{1,128}$")]
RestaurantId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_\-]{1,64}$")]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]

Source = Literal[
    "content", "collaborative", "matrix_factorization", "popularity", "geographic", "similarity"
]
Mode = Literal["personalized", "hybrid", "content", "collaborative", "similar"]
Strategy = Literal[
    "personalized",
    "sparse_user",
    "new_user_onboarding",
    "new_user_popularity",
    "unavailable",
    "similar",
]

# component name inside the engine -> public name
PUBLIC_SOURCE: dict[str, Source] = {
    "content": "content",
    "cf": "collaborative",
    "mf": "matrix_factorization",
    "popularity": "popularity",
    "geo": "geographic",
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeoPoint(Strict):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PriceRange(Strict):
    min: int = Field(default=1, ge=1, le=4)
    max: int = Field(default=4, ge=1, le=4)

    @model_validator(mode="after")
    def _ordered(self) -> PriceRange:
        if self.min > self.max:
            raise ValueError("price_range.min must be <= price_range.max")
        return self

    @property
    def levels(self) -> list[int]:
        return list(range(self.min, self.max + 1))


class Interaction(Strict):
    """Something the user did: positive weight = liked / visited, negative = disliked."""

    restaurant_id: RestaurantId
    weight: float = Field(default=1.0, ge=-10, le=10)
    timestamp: datetime | None = None  # for recency decay; None = now


class UserRequest(Strict):
    user_id: UserId
    location: GeoPoint | None = None
    radius_km: float | None = Field(default=None, gt=0, le=500)
    price_range: PriceRange | None = None
    cuisines: list[Name] = Field(default_factory=list, max_length=20)
    dietary: list[Name] = Field(default_factory=list, max_length=20)
    interactions: list[Interaction] = Field(default_factory=list, max_length=500)
    exclude_restaurant_ids: list[RestaurantId] = Field(default_factory=list, max_length=1000)
    include_closed: bool = False
    hour: int | None = Field(default=None, ge=0, le=23)  # the user's local hour

    @model_validator(mode="after")
    def _radius_needs_location(self):
        if self.radius_km is not None and self.location is None:
            raise ValueError("radius_km needs a location")
        return self


class RecommendationRequest(UserRequest):
    k: int = Field(default=10, ge=1, le=100)
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)  # 0 = pure relevance


class SimilarRequest(Strict):
    restaurant_id: RestaurantId
    k: int = Field(default=10, ge=1, le=100)
    exclude_restaurant_ids: list[RestaurantId] = Field(default_factory=list, max_length=1000)
    include_closed: bool = False


class ExplainRequest(UserRequest):
    restaurant_id: RestaurantId


class ExplanationFeatures(BaseModel):
    """Each model's opinion of this restaurant for this request, normalised to 0..1 within
    the candidate list (1 = that model's favourite among the candidates). None = the model
    could not score it (e.g. collaborative scores for a restaurant nobody has visited)."""

    content: float | None = None
    collaborative: float | None = None
    matrix_factorization: float | None = None
    popularity: float | None = None
    geographic: float | None = None
    price_match: float | None = None
    cuisine_match: float | None = None
    rating: float | None = None
    time_of_day: float | None = None
    distance_km: float | None = None


class RankedRestaurant(BaseModel):
    restaurant_id: str
    rank: int = Field(ge=1)
    score: float
    source: Source
    nominated_by: list[Source]
    features: ExplanationFeatures
    reasons: list[str] = Field(default_factory=list)


class RecommendationResult(BaseModel):
    model_version: str
    mode: Mode
    strategy: Strategy
    items: list[RankedRestaurant]
    candidates_considered: int = Field(ge=0)
    cached: bool = False


class ExplainResult(BaseModel):
    model_version: str
    restaurant_id: str
    eligible: bool  # passes the request's hard filters
    features: ExplanationFeatures
    reasons: list[str]


class VersionStatus(BaseModel):
    version: str
    created_at: str | None
    bundle_format: int
    compatible: bool
    reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ModelStatus(BaseModel):
    loaded: bool
    ready: bool
    model_version: str | None
    created_at: str | None = None
    loaded_at: str | None = None
    load_seconds: float | None = None
    warmup_seconds: float | None = None
    pinned_version: str | None = None
    n_restaurants: int | None = None
    n_users: int | None = None
    sources: list[Source] = Field(default_factory=list)
    production_ranker: str | None = None
    dataset_fingerprint: str | None = None
    available_versions: list[VersionStatus] = Field(default_factory=list)
    rejected_versions: list[VersionStatus] = Field(default_factory=list)
    cache: dict[str, float | str | None] = Field(default_factory=dict)
