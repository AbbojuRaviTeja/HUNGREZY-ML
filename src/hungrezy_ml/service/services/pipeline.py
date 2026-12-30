"""The inference pipeline behind POST /recommendations/*, in five separate stages:

    1. feature retrieval   who is asking: a trained user's history (a CSR row slice, O(row
                           length)), or the profile in the request (recency-decayed
                           interactions, cuisines, price levels, dietary tokens), plus
                           location / radius / hour
    2. filtering           hard eligibility as one vectorised mask over the catalogue: open,
                           radius, price range, exclusions, already visited, dismissed.
                           Applied BEFORE ranking, so an ineligible restaurant can never
                           take a slot
    3. candidate generation each source of the chosen ranker nominates its top N eligible
                           restaurants; merged and deduplicated (recsys/candidates.py)
    4. ranking             normalise, blend (or a single source), optional MMR diversity
    5. formatting          ids, rank, score, source, explanation features, reasons

Stage timings go to the `hungrezy_pipeline_stage_seconds` histogram. Nothing here trains:
every model was fitted offline and arrives in the bundle.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np

from hungrezy_ml.recsys.candidates import UserContext
from hungrezy_ml.recsys.explain import user_history
from hungrezy_ml.recsys.hybrid_engine import HybridRecommender
from hungrezy_ml.service.core.errors import UnknownRestaurantError
from hungrezy_ml.service.ranking.rankers import Mode
from hungrezy_ml.service.schemas.contract_v1 import HALF_LIFE_DAYS
from hungrezy_ml.service.schemas.recommendations import (
    PUBLIC_SOURCE,
    ExplainRequest,
    ExplainResult,
    ExplanationFeatures,
    RankedRestaurant,
    RecommendationRequest,
    RecommendationResult,
    SimilarRequest,
    UserRequest,
)
from hungrezy_ml.service.services.engine import RecommendationEngine

FEATURE_NAME = {
    "content": "content",
    "cf": "collaborative",
    "mf": "matrix_factorization",
    "popularity": "popularity",
    "geo": "geographic",
    "price": "price_match",
    "cuisine": "cuisine_match",
    "rating": "rating",
    "time": "time_of_day",
}


def _clean(v: float) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


class RecommendationPipeline:
    def __init__(self, engine: RecommendationEngine, metrics=None) -> None:
        self.engine = engine
        self.metrics = metrics

    @contextmanager
    def _stage(self, name: str):
        start = time.perf_counter()
        yield
        if self.metrics is not None and hasattr(self.metrics, "stage"):
            self.metrics.stage.labels(name).observe(time.perf_counter() - start)

    # ------------------------------------------------------------ 1. feature retrieval

    def context(self, req: UserRequest, now: datetime | None = None) -> UserContext:
        e = self.engine
        now = now or datetime.now(UTC)
        net: dict[int, float] = {}
        for it in req.interactions:
            i = e.item_index.get(it.restaurant_id)
            if i is None:
                continue  # a restaurant the model has never heard of carries no signal
            age = 0.0
            if it.timestamp is not None:
                ts = it.timestamp if it.timestamp.tzinfo else it.timestamp.replace(tzinfo=UTC)
                age = max((now - ts).total_seconds() / 86400, 0.0)
            net[i] = net.get(i, 0.0) + it.weight * 0.5 ** (age / HALF_LIFE_DAYS)
        disliked = [i for i, w in net.items() if w <= 0]
        liked = {i: w for i, w in net.items() if w > 0}
        exclude = list(disliked)
        uidx = e.user_index.get(req.user_id)
        if uidx is not None:  # a user the model was trained on: their row is the history
            items, values = user_history(e.bundle.als, uidx)
            for i, w in zip(items.tolist(), values.tolist(), strict=True):
                liked[i] = liked.get(i, 0.0) + max(w, 0.0)
            seen = e.bundle.train[uidx]
            if e._blocked is not None:
                seen = seen + e._blocked[uidx]
            exclude.extend(seen.indices.tolist())
        hist = np.fromiter(liked.keys(), dtype=np.int64, count=len(liked))
        wts = np.fromiter(liked.values(), dtype=np.float64, count=len(liked))
        loc = req.location
        return UserContext(
            user_idx=uidx,
            history_items=hist,
            history_weights=wts,
            cuisines=list(req.cuisines),
            price_levels=req.price_range.levels if req.price_range else [],
            extra_tokens=list(req.dietary),
            location=(loc.latitude, loc.longitude) if loc is not None else None,
            radius_km=req.radius_km,
            hour=req.hour,
            exclude_items=np.array(sorted(set(exclude)), dtype=np.int64),
        )

    # ------------------------------------------------------------ 2. filtering

    def eligibility(self, req: UserRequest, ctx: UserContext):
        loc = req.location
        mask, dist = self.engine.catalog.eligible(
            include_closed=req.include_closed,
            location=(loc.latitude, loc.longitude) if loc is not None else None,
            radius_km=req.radius_km,
            min_price=req.price_range.min if req.price_range else None,
            max_price=req.price_range.max if req.price_range else None,
            exclude=req.exclude_restaurant_ids,
        )
        if ctx.exclude_items.size:
            mask[ctx.exclude_items] = False
        if ctx.history_items.size:
            mask[ctx.history_items] = False  # already visited: never recommended back
        return mask, dist

    # ------------------------------------------------------------ 3-5

    def recommend(self, req: RecommendationRequest, mode: Mode) -> RecommendationResult:
        e = self.engine
        with self._stage("features"):
            ctx = self.context(req)
        with self._stage("filtering"):
            eligible, dist = self.eligibility(req, ctx)
        ranker: HybridRecommender = e.rankers[mode]
        with self._stage("candidates"):
            pool, raw = ranker.pool(ctx, eligible)
        with self._stage("ranking"):
            res = ranker.rank_pool(ctx, pool, raw, req.k, mmr_lambda=1.0 - req.diversity)
        if not res.weights:
            # Either nothing passes the hard filters (an honest empty result), or no
            # component of this ranker can score this user (e.g. collaborative without
            # history): say which, instead of substituting another model.
            return RecommendationResult(
                model_version=e.version,
                mode=mode,
                strategy=res.strategy if not eligible.any() else "unavailable",
                items=[],
                candidates_considered=res.pool_size,
            )
        with self._stage("formatting"):
            # Defensive: the mask was applied before ranking; this guards the invariant.
            keep = eligible[res.items]
            norm = ranker.normalise(raw)  # without the "typical" fill: unknown stays None
            rows = np.searchsorted(pool.items, res.items)
            items = []
            liked = {c for i in ctx.history_items for c in e._cuisines[int(i)]}
            liked |= set(ctx.cuisines)
            for r, (i, s, nominated) in enumerate(
                zip(res.items, res.scores, res.nominated_by, strict=True)
            ):
                if not keep[r]:
                    continue
                feats = self._features(ranker, norm[rows[r]], dist, int(i))
                contrib = {
                    n: res.weights.get(n, 0.0) * (feats.get(FEATURE_NAME[n]) or 0.0)
                    for n in nominated
                    if n in PUBLIC_SOURCE
                }
                primary = max(contrib, key=contrib.get) if contrib else nominated[0]
                items.append(
                    RankedRestaurant(
                        restaurant_id=str(e.catalog.ids[int(i)]),
                        rank=len(items) + 1,
                        score=round(float(s), 6),
                        source=PUBLIC_SOURCE[primary],
                        nominated_by=[PUBLIC_SOURCE[n] for n in nominated if n in PUBLIC_SOURCE],
                        features=ExplanationFeatures(**feats),
                        reasons=e._reasons(
                            int(i), "personalized" if ctx.history_items.size else "popular", liked
                        ),
                    )
                )
        return RecommendationResult(
            model_version=e.version,
            mode=mode,
            strategy=res.strategy,
            items=items,
            candidates_considered=res.pool_size,
        )

    def _features(self, ranker, row: np.ndarray, dist, item: int) -> dict:
        out = {
            FEATURE_NAME[n]: _clean(v)
            for n, v in zip(ranker.names_, row, strict=True)
            if n in FEATURE_NAME
        }
        out["distance_km"] = None if dist is None else _clean(dist[item])
        return out

    def similar(self, req: SimilarRequest) -> RecommendationResult:
        e = self.engine
        i = e.item_index.get(req.restaurant_id)
        if i is None:
            raise UnknownRestaurantError(req.restaurant_id)
        exclude = [*req.exclude_restaurant_ids, req.restaurant_id]
        found = e.similar_restaurants(req.restaurant_id, req.k + len(exclude), req.include_closed)
        drop = set(exclude)
        items = []
        for r in found:
            if r.business_id in drop:
                continue
            items.append(
                RankedRestaurant(
                    restaurant_id=r.business_id,
                    rank=len(items) + 1,
                    score=r.score,
                    source="similarity",
                    nominated_by=["similarity"],
                    features=ExplanationFeatures(),
                    reasons=r.reasons,
                )
            )
            if len(items) == req.k:
                break
        return RecommendationResult(
            model_version=e.version,
            mode="similar",
            strategy="similar",
            items=items,
            candidates_considered=len(e.catalog),
        )

    def explain(self, req: ExplainRequest) -> ExplainResult:
        """Why this restaurant would (or would not) suit the request: each model's normalised
        opinion of it among the user's candidates, plus human-readable reasons."""
        e = self.engine
        item = e.item_index.get(req.restaurant_id)
        if item is None:
            raise UnknownRestaurantError(req.restaurant_id)
        ctx = self.context(req)
        eligible, dist = self.eligibility(req, ctx)
        ranker = e.rankers["personalized"]
        mask = eligible.copy()
        mask[item] = True  # make sure the explained restaurant is in the pool
        pool, raw = ranker.pool(ctx, mask)
        row = np.searchsorted(pool.items, item)
        feats: dict = {"distance_km": None if dist is None else _clean(dist[item])}
        if row < len(pool) and pool.items[row] == item:
            feats = self._features(ranker, ranker.normalise(raw)[row], dist, item)
        from hungrezy_ml.service.schemas.common import Location, RecommendationFilters

        f = RecommendationFilters(
            location=Location(latitude=req.location.latitude, longitude=req.location.longitude)
            if req.location is not None
            else None,
            hour=req.hour,
        )
        liked = set(req.cuisines) | {c for i in ctx.history_items for c in e._cuisines[int(i)]}
        why = e._explain(item, ctx.history_items, ctx.history_weights, liked, f)
        return ExplainResult(
            model_version=e.version,
            restaurant_id=req.restaurant_id,
            eligible=bool(eligible[item]),
            features=ExplanationFeatures(**feats),
            reasons=[r.text for r in why.reasons],
        )
