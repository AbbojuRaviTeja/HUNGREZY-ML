"""Inference engine: turns a request into ranked restaurants. No HTTP code here, so it can
be tested directly and reused by batch jobs.

Strategy per request (switching hybrid):
  * personalized: a user known to the trained model. Weighted blend of ALS, content
    profile and Bayesian popularity (min-max normalised per request).
  * preferences: unknown to the model but has onboarding preferences or liked places.
    Content profile from preference tokens, plus an ALS fold-in from the liked places.
  * popular: nothing known. Bayesian weighted rating (location-aware if a location is given).

Hard filters (eligibility) are applied before ranking, so an ineligible restaurant can
never appear: closed (unless include_closed), outside the radius, above max_price, not in
the requested cuisines, explicitly excluded, or already visited.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import top_k
from hungrezy_ml.recsys.content import preference_tokens
from hungrezy_ml.recsys.context import distance_relevance, haversine_km, mmr_rerank
from hungrezy_ml.recsys.explain import (
    ASPECT_PHRASES,
    als_contributions,
    aspect_highlights,
    aspect_means,
    user_history,
)
from hungrezy_ml.recsys.hybrid import normalize_scores
from hungrezy_ml.service.bundle import ModelBundle
from hungrezy_ml.service.contract_v1 import MlRecommendRequest, decayed_weights
from hungrezy_ml.service.schemas import (
    ExplanationReason,
    ExplanationResponse,
    PreferenceAck,
    PreferenceUpdate,
    RecommendationFilters,
    RecommendedRestaurant,
)

DISTANCE_WEIGHT = 0.2
TIME_WEIGHT = 0.15  # weight of hour-of-day relevance when the request gives an hour
CHECKIN_POP_WEIGHT = 0.3  # share of visit popularity in the popularity signal
MMR_POOL = 100


class UnknownRestaurantError(KeyError):
    pass


@dataclass
class UserPreferences:
    cuisines: list[str] = field(default_factory=list)
    price_range: int | None = None
    liked_items: list[int] = field(default_factory=list)


class RecommendationEngine:
    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle
        self.user_index = {u: i for i, u in enumerate(bundle.user_ids)}
        self.item_index = {b: i for i, b in enumerate(bundle.items["business_id"])}
        items = bundle.items
        self._lat = items["latitude"].to_numpy(dtype=np.float64)
        self._lon = items["longitude"].to_numpy(dtype=np.float64)
        price = items["price_range"].astype("Float64")
        self._price = price.to_numpy(dtype=np.float64, na_value=np.nan)
        self._open = items["is_open"].fillna(0).to_numpy() == 1
        self._cuisines = [list(c) if c is not None else [] for c in items["cuisines"]]
        self._cuisine_sets = [{c.lower() for c in cs} for cs in self._cuisines]
        self._pop = normalize_scores(bundle.popularity.score(np.array([0]))[:1])[0]
        ck = getattr(bundle, "checkins", None)
        self._checkins = ck
        if ck is not None and ck.n_checkins > 0:
            # Ratings say how good a place is (by a vocal minority); check-ins say how many
            # actually go. log1p because visit counts are heavy-tailed.
            visits = normalize_scores(np.log1p(ck.popularity)[None, :])[0]
            self._pop = (1 - CHECKIN_POP_WEIGHT) * self._pop + CHECKIN_POP_WEIGHT * visits
        self._blocked = getattr(bundle, "blocked", None)
        self._semantic = getattr(bundle, "semantic", None)
        self._sentiment = getattr(bundle, "sentiment", None)
        self._aspect_means = aspect_means(self._sentiment) if self._sentiment is not None else {}
        self._prefs: dict[str, UserPreferences] = {}
        self._lock = threading.Lock()  # preference writes may come from concurrent requests

    # ------------------------------------------------------------------ helpers

    @property
    def version(self) -> str:
        return self.bundle.version

    def _eligible(self, f: RecommendationFilters) -> tuple[np.ndarray, np.ndarray | None]:
        mask = np.ones(self.bundle.n_items, dtype=bool) if f.include_closed else self._open.copy()
        dist = None
        if f.location is not None:
            dist = haversine_km(f.location.latitude, f.location.longitude, self._lat, self._lon)
            mask &= dist <= f.location.radius_km
        if f.max_price is not None:
            mask &= ~(self._price > f.max_price)  # unknown price is allowed through
        if f.cuisines:
            wanted = {c.lower() for c in f.cuisines}
            mask &= np.array([bool(s & wanted) for s in self._cuisine_sets])
        for b in f.exclude_business_ids:
            i = self.item_index.get(b)
            if i is not None:
                mask[i] = False
        return mask, dist

    def _content_scores_from_prefs(self, p: UserPreferences) -> np.ndarray | None:
        toks = preference_tokens(p.cuisines, p.price_range)
        if p.liked_items:
            docs = self.bundle.content.item_docs
            toks += [t for i in p.liked_items for t in docs[i]]
        if not toks:
            return None
        prof = self.bundle.content.profile_from_tokens(toks)
        if prof.nnz == 0:
            return None
        return self.bundle.content.score_profiles(prof)[0]

    def _reasons(self, item: int, strategy: str, liked_cuisines: set[str]) -> list[str]:
        shared = sorted(set(self._cuisines[item]) & liked_cuisines)
        if shared:
            return [f"Matches your interest in {', '.join(shared[:2])}"]
        if strategy == "search":
            return ["Matches your search"]
        if strategy == "personalized":
            return ["Liked by people with similar taste"]
        return ["Highly rated"]

    def _to_items(self, idx, scores, dist, strategy, liked_cuisines) -> list[RecommendedRestaurant]:
        rows = self.bundle.items
        out = []
        for i, s in zip(idx, scores, strict=True):
            if i < 0:
                continue
            r = rows.iloc[int(i)]
            price = r["price_range"]
            out.append(
                RecommendedRestaurant(
                    business_id=str(r["business_id"]),
                    name=r["name"],
                    city=r["city"],
                    score=round(float(s), 6),
                    cuisines=self._cuisines[int(i)],
                    price_range=None if price is None or np.isnan(price) else int(price),
                    stars=None if r["stars"] is None else float(r["stars"]),
                    distance_km=None if dist is None else round(float(dist[int(i)]), 3),
                    reasons=self._reasons(int(i), strategy, liked_cuisines),
                )
            )
        return out

    # ------------------------------------------------------------------ public API

    def recommend(self, user_id: str, f: RecommendationFilters):
        b = self.bundle
        eligible, dist = self._eligible(f)
        seen_row = sp.csr_matrix((1, b.n_items))
        uidx = self.user_index.get(user_id)
        prefs = self._prefs.get(user_id)
        liked_cuisines: set[str] = set(prefs.cuisines) if prefs else set()

        if uidx is not None:
            strategy = "personalized"
            u = np.array([uidx])
            w = b.weights
            scores = (
                w["als"] * normalize_scores(b.als.score(u))[0]
                + w["content"] * normalize_scores(b.content.score(u))[0]
                + w["popularity"] * self._pop
            )
            pc = self._content_scores_from_prefs(prefs) if prefs else None
            if pc is not None:  # explicit preferences refine the learned profile
                scores = 0.8 * scores + 0.2 * normalize_scores(pc[None, :])[0]
            seen_row = b.train[uidx]
            if self._blocked is not None:  # dismissed or unsaved: never show again
                seen_row = seen_row + self._blocked[uidx]
            liked_cuisines |= {c for i in seen_row.indices for c in self._cuisines[i]}
        elif prefs is not None and (prefs.cuisines or prefs.liked_items):
            strategy = "preferences"
            parts = [0.3 * self._pop]
            pc = self._content_scores_from_prefs(prefs)
            if pc is not None:
                parts.append(0.5 * normalize_scores(pc[None, :])[0])
            if prefs.liked_items:
                x = b.als.fold_in(np.array(prefs.liked_items))
                parts.append(0.2 * normalize_scores((x @ b.als.item_factors_.T)[None, :])[0])
                liked = prefs.liked_items
                seen_row = sp.csr_matrix(
                    (np.ones(len(liked)), ([0] * len(liked), liked)), shape=(1, b.n_items)
                )
            scores = np.sum(parts, axis=0)
        else:
            strategy = "popular"
            scores = self._pop.copy()

        if dist is not None:
            scores = (1 - DISTANCE_WEIGHT) * scores + DISTANCE_WEIGHT * distance_relevance(dist)
        if f.hour is not None and self._checkins is not None:
            rel = self._checkins.hour_relevance(f.hour)
            scores = (1 - TIME_WEIGHT) * scores + TIME_WEIGHT * rel

        pool = MMR_POOL if f.diversity > 0 else f.k
        idx, sc = top_k(scores[None, :], pool, exclude=seen_row, eligible=eligible)
        idx, sc = idx[0], sc[0]
        if f.diversity > 0:
            valid = idx >= 0
            order = mmr_rerank(idx[valid], sc[valid], self._cuisine_sets, f.k, lam=1 - f.diversity)
            lookup = dict(zip(idx[valid].tolist(), sc[valid].tolist(), strict=True))
            idx, sc = order, np.array([lookup[i] for i in order])
        idx, sc = idx[: f.k], sc[: f.k]
        return strategy, self._to_items(idx, sc, dist, strategy, liked_cuisines)

    def recommend_batch(self, user_ids: list[str], k: int) -> dict[str, list[str]]:
        """Batch inference for known users in one matrix pass (e.g. nightly cache warm-up)."""
        b = self.bundle
        known = [(u, self.user_index[u]) for u in user_ids if u in self.user_index]
        out: dict[str, list[str]] = {}
        if known:
            idx = np.array([i for _, i in known])
            w = b.weights
            scores = (
                w["als"] * normalize_scores(b.als.score(idx))
                + w["content"] * normalize_scores(b.content.score(idx))
                + w["popularity"] * self._pop[None, :]
            )
            items, _ = top_k(scores, k, exclude=b.train[idx], eligible=self._open)
            ids = b.items["business_id"].to_numpy()
            for (u, _), row in zip(known, items, strict=True):
                out[u] = [str(ids[i]) for i in row if i >= 0]
        cold = [u for u in user_ids if u not in out]
        if cold:
            top, _ = top_k(self._pop[None, :], k, eligible=self._open)
            fallback = [str(b.items["business_id"].iloc[i]) for i in top[0] if i >= 0]
            for u in cold:
                out[u] = fallback
        return out

    def similar_restaurants(self, business_id: str, k: int, include_closed: bool = False):
        i = self.item_index.get(business_id)
        if i is None:
            raise UnknownRestaurantError(business_id)
        b = self.bundle
        content = b.content.score_profiles(b.content.item_vectors_[i])
        q = b.als.item_factors_
        norms = np.linalg.norm(q, axis=1)
        norms[norms == 0] = 1.0
        als = ((q @ q[i]) / (norms * norms[i]))[None, :]
        cf_weight = 0.5 if np.linalg.norm(q[i]) > 0 else 0.0  # unseen item: content only
        scores = (1 - cf_weight) * normalize_scores(content) + cf_weight * normalize_scores(als)
        excl = sp.csr_matrix(([1.0], ([0], [i])), shape=(1, b.n_items))
        eligible = None if include_closed else self._open
        idx, sc = top_k(scores, k, exclude=excl, eligible=eligible)
        return self._to_items(idx[0], sc[0], None, "similar", set(self._cuisines[i]))

    def cuisine_restaurants(self, cuisine: str, f: RecommendationFilters):
        f = f.model_copy(update={"cuisines": [cuisine]})
        eligible, dist = self._eligible(f)
        scores = self._pop.copy()
        if dist is not None:
            scores = (1 - DISTANCE_WEIGHT) * scores + DISTANCE_WEIGHT * distance_relevance(dist)
        idx, sc = top_k(scores[None, :], f.k, eligible=eligible)
        return self._to_items(idx[0], sc[0], dist, "popular", {cuisine})

    def similar_cuisines(self, cuisine: str, k: int) -> list[tuple[str, float]]:
        sim = self.bundle.cuisine_sim
        match = {c.lower(): c for c in sim.index}.get(cuisine.lower())
        if match is None:
            raise KeyError(cuisine)
        row = sim.loc[match].drop(match)
        row = row[row > 0].sort_values(ascending=False).head(k)
        return [(str(c), float(v)) for c, v in row.items()]

    def update_preferences(self, user_id: str, upd: PreferenceUpdate) -> PreferenceAck:
        known, unknown = [], []
        for bid in upd.liked_business_ids:
            (known if bid in self.item_index else unknown).append(bid)
        prefs = UserPreferences(
            cuisines=upd.cuisines,
            price_range=upd.price_range,
            liked_items=sorted({self.item_index[b] for b in known}),
        )
        with self._lock:
            self._prefs[user_id] = prefs
        return PreferenceAck(
            user_id=user_id,
            cuisines=prefs.cuisines,
            price_range=prefs.price_range,
            liked_business_ids=known,
            unknown_business_ids=unknown,
        )

    # ------------------------------------------------------------------ v1 contract

    # ------------------------------------------------------------------ search

    def search(self, query: str, f: RecommendationFilters) -> list[RecommendedRestaurant]:
        """Free-text search (nlp/semantic.py), under the same filters as recommendations."""
        if self._semantic is None:
            raise RuntimeError("this model bundle has no search index")
        eligible, dist = self._eligible(f)
        sim = self._semantic.query_scores(query)
        eligible &= sim > 0  # nothing in common with the query: not a result
        # Relevance first; quality only separates near-equal matches.
        scores = 0.9 * sim + 0.1 * self._pop
        if dist is not None:
            scores = (1 - DISTANCE_WEIGHT) * scores + DISTANCE_WEIGHT * distance_relevance(dist)
        idx, sc = top_k(scores[None, :], f.k, eligible=eligible)
        return self._to_items(idx[0], sc[0], dist, "search", set())

    # ------------------------------------------------------------------ explanations

    def _explain(
        self,
        item: int,
        hist_items: np.ndarray,
        hist_values: np.ndarray,
        liked_cuisines: set[str],
        f: RecommendationFilters,
    ) -> ExplanationResponse:
        b = self.bundle
        names = b.items["name"].tolist()
        ids = b.items["business_id"].tolist()
        reasons: list[ExplanationReason] = []
        als_score = None
        if hist_items.size:
            als_score, parts = als_contributions(b.als, hist_items, hist_values, item)
            positive = [p for p in parts if p.contribution > 0 and p.item != item]
            total = sum(p.contribution for p in positive)
            for p in positive[:3]:
                reasons.append(
                    ExplanationReason(
                        kind="liked_similar",
                        text=f"Because you liked {names[p.item]}",
                        weight=round(p.contribution / total, 4),
                        business_id=ids[p.item],
                    )
                )
        shared = sorted(set(self._cuisines[item]) & liked_cuisines)
        if shared:
            reasons.append(
                ExplanationReason(kind="cuisine", text=f"Serves {', '.join(shared[:3])}")
            )
        praised = []
        if self._sentiment is not None:
            praised = aspect_highlights(self._sentiment.iloc[item], self._aspect_means)[:2]
        for a, score, n in praised:
            reasons.append(
                ExplanationReason(
                    kind="aspect",
                    text=f"Reviewers praise {ASPECT_PHRASES[a]} ({n} mentions)",
                    weight=round(score, 4),
                )
            )
        if f.location is not None:
            d = float(
                haversine_km(
                    f.location.latitude, f.location.longitude, self._lat[item], self._lon[item]
                )
            )
            reasons.append(ExplanationReason(kind="distance", text=f"{d:.1f} km away"))
        if f.hour is not None and self._checkins is not None and self._checkins.n_checkins:
            rel = float(self._checkins.hour_relevance(f.hour)[item])
            if rel >= 0.8:
                reasons.append(
                    ExplanationReason(
                        kind="time_of_day",
                        text=f"Usually busy around {f.hour:02d}:00",
                        weight=round(rel, 4),
                    )
                )
        stars, n_reviews = b.items["stars"].iloc[item], b.items["review_count"].iloc[item]
        if stars is not None and not np.isnan(stars) and stars >= 4.0:
            reasons.append(
                ExplanationReason(
                    kind="quality", text=f"Rated {stars:.1f} from {int(n_reviews)} reviews"
                )
            )
        return ExplanationResponse(
            business_id=ids[item],
            model_version=self.version,
            als_score=None if als_score is None else round(als_score, 6),
            reasons=reasons,
        )

    def _item(self, business_id: str) -> int:
        i = self.item_index.get(business_id)
        if i is None:
            raise UnknownRestaurantError(business_id)
        return i

    def explain(
        self, user_id: str, business_id: str, f: RecommendationFilters
    ) -> ExplanationResponse:
        item = self._item(business_id)
        uidx = self.user_index.get(user_id)
        prefs = self._prefs.get(user_id)
        liked_cuisines = set(prefs.cuisines) if prefs else set()
        if uidx is not None:
            hist_items, hist_values = user_history(self.bundle.als, uidx)
        elif prefs is not None and prefs.liked_items:
            hist_items = np.array(prefs.liked_items, dtype=np.int64)
            hist_values = np.ones(len(hist_items))
        else:
            hist_items, hist_values = np.zeros(0, dtype=np.int64), np.zeros(0)
        liked_cuisines |= {c for i in hist_items for c in self._cuisines[int(i)]}
        return self._explain(item, hist_items, hist_values, liked_cuisines, f)

    def explain_profile(self, req: MlRecommendRequest, business_id: str) -> ExplanationResponse:
        """Explain for a profile sent by the backend, matching recommend_profile's fold-in."""
        item = self._item(business_id)
        positives, _ = decayed_weights(req.profile.interactions)
        liked = {self.item_index[x]: w for x, w in positives.items() if x in self.item_index}
        hist_items = np.fromiter(liked.keys(), dtype=np.int64, count=len(liked))
        hist_values = np.fromiter(liked.values(), dtype=np.float64, count=len(liked))
        wanted = set(req.profile.cuisines) | {c for i in liked for c in self._cuisines[i]}
        return self._explain(item, hist_items, hist_values, wanted, RecommendationFilters())

    def recommend_profile(self, req: MlRecommendRequest) -> list[tuple[str, float, str]]:
        """Score from a profile sent by the backend (see contract_v1.py).

        Returns (business_id, score, reason) for the top k open, non-excluded places.
        Location and live business rules are applied by the backend, which over-fetches.
        """
        b = self.bundle
        positives, dismissed = decayed_weights(req.profile.interactions)
        liked = {self.item_index[x]: w for x, w in positives.items() if x in self.item_index}

        toks = preference_tokens(req.profile.cuisines + req.profile.dietary)
        toks += [f"price={p}" for p in req.profile.price_levels if 1 <= p <= 4]
        docs = b.content.item_docs
        parts: list[tuple[float, np.ndarray]] = [(0.3, self._pop)]
        for i, w in liked.items():  # liked places shape the content profile, by weight
            toks += docs[i] * max(1, round(w))
        if toks:
            prof = b.content.profile_from_tokens(toks)
            if prof.nnz:
                parts.append((0.4, normalize_scores(b.content.score_profiles(prof))[0]))
        if liked:
            items = np.fromiter(liked.keys(), dtype=np.int64)
            vals = np.fromiter(liked.values(), dtype=np.float64)
            x = b.als.fold_in(items, vals)
            parts.append((0.3, normalize_scores((x @ b.als.item_factors_.T)[None, :])[0]))
        total = sum(w for w, _ in parts)
        scores = sum(w * s for w, s in parts) / total

        eligible = self._open.copy()
        for x in set(req.exclude_business_ids) | dismissed:
            i = self.item_index.get(x)
            if i is not None:
                eligible[i] = False
        idx, sc = top_k(scores[None, :], req.k, eligible=eligible)
        wanted = {c for c in req.profile.cuisines}
        wanted |= {c for i in liked for c in self._cuisines[i]}
        strategy = "personalized" if liked else ("preferences" if toks else "popular")
        ids = b.items["business_id"].to_numpy()
        return [
            (str(ids[i]), round(float(s), 6), self._reasons(int(i), strategy, wanted)[0])
            for i, s in zip(idx[0], sc[0], strict=True)
            if i >= 0
        ]

    def similar_ids(self, business_id: str, k: int) -> list[tuple[str, float, str]]:
        return [
            (r.business_id, r.score, r.reasons[0] if r.reasons else "Similar place")
            for r in self.similar_restaurants(business_id, k)
        ]
