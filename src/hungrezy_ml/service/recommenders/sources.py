"""Candidate sources and features, built from a model bundle.

Each recommender family of the bundle becomes one scorer of the hybrid engine
(recsys/candidates.py): content (TF-IDF profile), collaborative (item-KNN, if the bundle
has it), matrix factorisation (ALS, with fold-in for app users), popularity (ratings
blended with visit counts) and geography (distance decay), plus the price / cuisine /
rating / time-of-day features that score but never nominate.
"""

from __future__ import annotations

import numpy as np

from hungrezy_ml.recsys.candidates import (
    CollaborativeSource,
    ContentSource,
    CuisineFeature,
    GeoSource,
    MatrixFactorizationSource,
    PopularitySource,
    PriceFeature,
    RatingFeature,
    Scorer,
    TimeFeature,
)
from hungrezy_ml.recsys.context import DEFAULT_TAU_KM, rating_score
from hungrezy_ml.recsys.hybrid import normalize_scores
from hungrezy_ml.service.repositories.catalog import RestaurantCatalog

CHECKIN_POP_WEIGHT = 0.3  # share of visit popularity in the popularity signal


def popularity_signal(bundle) -> np.ndarray:
    """Bayesian rating popularity, blended with check-in volume when the bundle has it.
    Ratings say how good a place is (by a vocal minority); check-ins say how many actually
    go. log1p because visit counts are heavy-tailed."""
    pop = normalize_scores(bundle.popularity.score(np.array([0]))[:1])[0]
    ck = getattr(bundle, "checkins", None)
    if ck is not None and ck.n_checkins > 0:
        visits = normalize_scores(np.log1p(ck.popularity)[None, :])[0]
        pop = (1 - CHECKIN_POP_WEIGHT) * pop + CHECKIN_POP_WEIGHT * visits
    return pop


def build_sources(bundle, catalog: RestaurantCatalog, popularity: np.ndarray) -> dict[str, Scorer]:
    params = bundle.params or {}
    tau = float(params.get("tau_km", DEFAULT_TAU_KM))
    scorers: list[Scorer] = [
        ContentSource(bundle.content),
        MatrixFactorizationSource(bundle.als),
        PopularitySource(popularity),
        GeoSource(catalog.lat, catalog.lon, tau_km=tau),
        PriceFeature(catalog.price),
        CuisineFeature(catalog.cuisine_sets),
        RatingFeature(rating_score(catalog.stars, catalog.review_count)),
        TimeFeature(getattr(bundle, "checkins", None)),
    ]
    knn = getattr(bundle, "knn", None)
    if knn is not None:  # bundles saved before the hybrid engine have no CF source
        scorers.append(CollaborativeSource(knn))
    return {s.name: s for s in scorers}
