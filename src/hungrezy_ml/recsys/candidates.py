"""Candidate generation: independent sources nominate restaurants, the hybrid ranks them.

Two-stage ranking. Scoring every restaurant with every model and every context feature
is wasteful, and no single model sees everything:
    content     restaurants whose metadata matches the user's taste (works for NEW places)
    cf          item-based collaborative filtering from the user's history
    mf          ALS matrix factorisation (known user, or a fold-in from the history)
    popularity  well-rated, much-visited places (works for everyone)
    geo         the nearest places (when a location is known)
Each source nominates its top-N among ELIGIBLE restaurants (open, in radius, not seen,
not dismissed); the union is deduplicated and keeps every source's score. The candidate
stage sets recall (a restaurant nobody nominates can never be shown); the ranker sets
precision.

Every scorer returns a full-catalogue score vector with NaN where it CANNOT score (a new
restaurant for cf / mf, unknown coordinates for geo), or None when it has nothing for
this user at all (no history for cf, no location for geo). So after merging, each
candidate also gets the scores of the sources that did not nominate it: "missing" then
means truly missing, never "not nominated".

Context features (price, cuisine affinity, rating, time of day) use the same interface
with nominates = False: they score candidates but do not add any.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.content import ContentBasedRecommender, preference_tokens
from hungrezy_ml.recsys.context import (
    DEFAULT_TAU_KM,
    Decay,
    cuisine_affinity,
    cuisine_scores,
    distance_decay,
    haversine_km,
    price_compatibility,
)
from hungrezy_ml.recsys.knn import ItemKNNRecommender
from hungrezy_ml.recsys.mf import ALSRecommender


def _ints(x) -> np.ndarray:
    return np.asarray(x if x is not None else [], dtype=np.int64).ravel()


@dataclass
class UserContext:
    """Everything known about the person asking, in model indices.

    user_idx: row in the trained matrices, or None for anyone the models were not
    trained on (every app user). history_items / history_weights: positive interactions
    (weights already recency-decayed by the caller). exclude_items: never recommend.
    """

    user_idx: int | None = None
    history_items: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    history_weights: np.ndarray | None = None
    cuisines: list[str] = field(default_factory=list)
    price_levels: list[int] = field(default_factory=list)
    extra_tokens: list[str] = field(default_factory=list)  # e.g. dietary choices
    location: tuple[float, float] | None = None
    radius_km: float | None = None
    hour: int | None = None
    exclude_items: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __post_init__(self) -> None:
        self.history_items = _ints(self.history_items)
        self.exclude_items = _ints(self.exclude_items)
        if self.history_weights is None:
            self.history_weights = np.ones(self.history_items.size)
        self.history_weights = np.asarray(self.history_weights, dtype=np.float64).ravel()
        if self.history_weights.size != self.history_items.size:
            raise ValueError("history_weights must match history_items")
        if np.any(self.history_weights < 0):
            raise ValueError("history weights must be >= 0 (remove negatives upstream)")

    @property
    def n_interactions(self) -> int:
        return int(self.history_items.size)

    @property
    def has_preferences(self) -> bool:
        return bool(self.cuisines or self.price_levels or self.extra_tokens)


class Scorer:
    """Full-catalogue scores for one user: (I,) with NaN = cannot score, or None."""

    name: str = "scorer"
    nominates: bool = True
    # True when scores are already on an absolute 0..1 scale (decay, compatibility,
    # affinity): percentile normalisation may then use them as they are.
    bounded: bool = False

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        raise NotImplementedError


@dataclass(frozen=True)
class Candidates:
    source: str
    items: np.ndarray
    scores: np.ndarray


def generate(scorer: Scorer, ctx: UserContext, n: int, eligible: np.ndarray) -> Candidates:
    """Top-n eligible, scorable items of one source, best first (ties: lower index)."""
    s = scorer.scores(ctx)
    if s is None or n <= 0:
        return Candidates(scorer.name, np.zeros(0, dtype=np.int64), np.zeros(0))
    ok = np.flatnonzero(eligible & ~np.isnan(s))
    if ok.size == 0:
        return Candidates(scorer.name, np.zeros(0, dtype=np.int64), np.zeros(0))
    order = np.lexsort((ok, -s[ok]))[:n]
    return Candidates(scorer.name, ok[order], s[ok[order]])


@dataclass
class CandidatePool:
    """Merged, deduplicated candidates (sorted by item index).

    nominated[p, m]: source m put item p in its top-N. source_scores[p, m]: the score it
    nominated it with (NaN if it did not). The hybrid then scores every candidate with
    every component; `typical` holds, per component, its median over the whole
    catalogue (set by HybridRecommender.pool), the neutral value for missing scores.
    """

    items: np.ndarray
    sources: list[str]
    nominated: np.ndarray
    source_scores: np.ndarray
    typical: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.items.size)


def merge_candidates(candidates: Sequence[Candidates]) -> CandidatePool:
    sources = [c.source for c in candidates]
    if len(set(sources)) != len(sources):
        raise ValueError("each source may appear once")
    items = (
        np.unique(np.concatenate([c.items for c in candidates]))
        if candidates
        else np.zeros(0, dtype=np.int64)
    )
    nominated = np.zeros((items.size, len(sources)), dtype=bool)
    scores = np.full((items.size, len(sources)), np.nan)
    for m, c in enumerate(candidates):
        if len(np.unique(c.items)) != c.items.size:
            raise ValueError(f"source {c.source!r} nominated an item twice")
        pos = np.searchsorted(items, c.items)
        nominated[pos, m] = True
        scores[pos, m] = c.scores
    return CandidatePool(items.astype(np.int64), sources, nominated, scores)


# ------------------------------------------------------------------------ sources


class ContentSource(Scorer):
    """TF-IDF cosine between the user's profile and each restaurant's metadata.

    Known user: learned profile from their ratings, refined by explicit preferences (0.8 /
    0.2, as before). Anyone else: a profile from onboarding tokens plus the documents of
    the places they liked, each repeated by its (rounded) weight. Restaurants with no
    metadata at all cannot be compared: NaN.
    """

    name = "content"

    def __init__(self, model: ContentBasedRecommender) -> None:
        self.model = model
        vec = model.item_vectors_
        self._has_doc = np.asarray(abs(vec).sum(axis=1)).ravel() > 0

    def _token_scores(self, ctx: UserContext) -> np.ndarray | None:
        toks = preference_tokens(ctx.cuisines)
        toks += [f"price={p}" for p in ctx.price_levels if 1 <= p <= 4]
        toks += preference_tokens(ctx.extra_tokens)
        docs = self.model.item_docs
        if ctx.user_idx is None:
            for i, w in zip(ctx.history_items, ctx.history_weights, strict=True):
                toks += docs[int(i)] * max(1, round(float(w)))
        if not toks:
            return None
        prof = self.model.profile_from_tokens(toks)
        if prof.nnz == 0:
            return None
        return self.model.score_profiles(prof)[0]

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        learned = None
        if ctx.user_idx is not None and self.model.train_[ctx.user_idx].nnz:
            learned = self.model.score(np.array([ctx.user_idx]))[0]
        tok = self._token_scores(ctx)
        if learned is None and tok is None:
            return None
        if learned is None:
            s = tok
        elif tok is None:
            s = learned
        else:
            s = 0.8 * learned + 0.2 * tok
        return np.where(self._has_doc, s, np.nan)


class CollaborativeSource(Scorer):
    """Item-based CF from the history: s_i = sum_j w_j sim(j, i) over the stored top-k.

    Needs no trained user row, so it serves app users as well. Restaurants with no
    training interactions have no neighbours: NaN.
    """

    name = "cf"

    def __init__(self, model: ItemKNNRecommender) -> None:
        self.model = model
        self._known = np.diff(model.train_.tocsc().indptr) > 0

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        if ctx.n_interactions == 0:
            return None
        n_items = self.model.sim_.shape[0]
        row = sp.csr_matrix(
            (ctx.history_weights, (np.zeros(ctx.n_interactions), ctx.history_items)),
            shape=(1, n_items),
        )
        s = np.asarray((row @ self.model.sim_).todense(), dtype=np.float64).ravel()
        return np.where(self._known, s, np.nan)


class MatrixFactorizationSource(Scorer):
    """ALS: x_u . y_i for a trained user, else an exact fold-in from the history."""

    name = "mf"

    def __init__(self, model: ALSRecommender) -> None:
        self.model = model
        self._known = np.linalg.norm(model.item_factors_, axis=1) > 0

    def user_vector(self, ctx: UserContext) -> np.ndarray | None:
        m = self.model
        if ctx.user_idx is not None and np.linalg.norm(m.user_factors_[ctx.user_idx]) > 0:
            return m.user_factors_[ctx.user_idx]
        if ctx.n_interactions:
            return m.fold_in(ctx.history_items, ctx.history_weights)
        return None

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        x = self.user_vector(ctx)
        if x is None:
            return None
        return np.where(self._known, self.model.item_factors_ @ x, np.nan)


class PopularitySource(Scorer):
    """A fixed quality / popularity score per restaurant (the same for every user)."""

    name = "popularity"

    def __init__(self, item_scores: np.ndarray) -> None:
        self.item_scores = np.asarray(item_scores, dtype=np.float64)

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        return self.item_scores


class GeoSource(Scorer):
    """G(u, i) = decay(haversine(user, i)), km. Nominates within ctx.radius_km if set."""

    name, bounded = "geo", True

    def __init__(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        *,
        tau_km: float = DEFAULT_TAU_KM,
        kind: Decay = "exponential",
    ) -> None:
        if tau_km <= 0:
            raise ValueError("tau_km must be positive")
        self.lat = np.asarray(lat, dtype=np.float64)
        self.lon = np.asarray(lon, dtype=np.float64)
        self.tau_km, self.kind = tau_km, kind

    def distances(self, ctx: UserContext) -> np.ndarray | None:
        if ctx.location is None:
            return None
        return haversine_km(ctx.location[0], ctx.location[1], self.lat, self.lon)

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        d = self.distances(ctx)
        if d is None:
            return None
        g = distance_decay(d, self.tau_km, self.kind)
        if ctx.radius_km is not None:
            g = np.where(d <= ctx.radius_km, g, np.nan)  # outside the radius: not a candidate
        return g


# --------------------------------------------------------------- context features


class PriceFeature(Scorer):
    name, nominates, bounded = "price", False, True

    def __init__(self, price: np.ndarray) -> None:
        self.price = np.asarray(price, dtype=np.float64)

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        return price_compatibility(self.price, ctx.price_levels) if ctx.price_levels else None


class CuisineFeature(Scorer):
    """Affinity to the item's cuisines from the (recency-weighted) history + onboarding."""

    name, nominates, bounded = "cuisine", False, True

    def __init__(self, item_cuisines: Sequence[set[str]], onboarding_weight: float = 2.0) -> None:
        self.item_cuisines = [{c.lower() for c in cs} for cs in item_cuisines]
        self.onboarding_weight = onboarding_weight

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        aff = cuisine_affinity(
            self.item_cuisines,
            ctx.history_items,
            ctx.history_weights,
            ctx.cuisines,
            onboarding_weight=self.onboarding_weight,
        )
        if not aff:
            return None
        s = cuisine_scores(self.item_cuisines, aff)
        return np.where([bool(c) for c in self.item_cuisines], s, np.nan)


class RatingFeature(Scorer):
    name, nominates, bounded = "rating", False, True

    def __init__(self, rating: np.ndarray) -> None:
        self.rating = np.asarray(rating, dtype=np.float64)

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        return self.rating


class TimeFeature(Scorer):
    """How busy each place is at the requested hour relative to its own peak (check-ins)."""

    name, nominates, bounded = "time", False, True

    def __init__(self, checkins) -> None:  # recsys.popularity.CheckinFeatures
        self.checkins = checkins

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        if ctx.hour is None or self.checkins is None or not self.checkins.n_checkins:
            return None
        return np.asarray(self.checkins.hour_relevance(ctx.hour), dtype=np.float64)


def scorer_map(scorers: Sequence[Scorer]) -> Mapping[str, Scorer]:
    out = {s.name: s for s in scorers}
    if len(out) != len(scorers):
        raise ValueError("scorer names must be unique")
    return out
