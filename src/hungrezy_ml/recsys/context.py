"""Location, price and diversity: context signals on top of the collaborative scores.

Haversine distance between (lat1, lon1) and (lat2, lon2), in radians, Earth radius R:
    a = sin^2(dlat/2) + cos(lat1) cos(lat2) sin^2(dlon/2)
    d = 2 R arcsin(sqrt(a))
Distance relevance: exp(-d / scale_km). It decays smoothly; 1 at the user's location.

Price relevance: 1 - |p_item - p_user| / 3 on Yelp's 1..4 scale. Unknown price gives 0.5
(neutral), so restaurants without price data are neither boosted nor buried.

MMR diversity re-ranking (Carbonell & Goldstein 1998): build the list greedily:
    next = argmax_{i not in S} [ lambda * rel(i) - (1 - lambda) * max_{j in S} sim(i, j) ]
lambda = 1 is pure relevance; lower lambda trades relevance for cuisine variety.
Cost O(n * k) similarity lookups for a list of k from n candidates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(x, dtype=np.float64)) for x in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def distance_relevance(distance_km: np.ndarray, scale_km: float = 5.0) -> np.ndarray:
    if scale_km <= 0:
        raise ValueError("scale_km must be positive")
    return np.exp(-np.asarray(distance_km, dtype=np.float64) / scale_km)


def price_relevance(item_price: np.ndarray, user_price: float | None) -> np.ndarray:
    p = np.asarray(item_price, dtype=np.float64)
    if user_price is None or np.isnan(user_price):
        return np.full(p.shape, 0.5)
    rel = 1.0 - np.abs(p - user_price) / 3.0
    return np.where(np.isnan(p), 0.5, np.clip(rel, 0.0, 1.0))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_rerank(
    candidates: np.ndarray,
    relevance: np.ndarray,
    item_tags: Sequence[set[str]],
    k: int,
    *,
    lam: float = 0.7,
) -> np.ndarray:
    """Greedy MMR on cuisine-tag Jaccard similarity. relevance is aligned with candidates."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    cand = list(map(int, candidates))
    rel = dict(zip(cand, np.asarray(relevance, dtype=np.float64), strict=True))
    if rel and np.ptp(list(rel.values())) > 0:  # put relevance on [0, 1], like the similarity
        lo, span = min(rel.values()), np.ptp(list(rel.values()))
        rel = {i: (v - lo) / span for i, v in rel.items()}
    selected: list[int] = []
    remaining = set(cand)
    while remaining and len(selected) < k:

        def mmr(i: int) -> tuple[float, int]:
            div = max((jaccard(item_tags[i], item_tags[j]) for j in selected), default=0.0)
            return (lam * rel[i] - (1 - lam) * div, -i)  # -i: deterministic tie-break

        best = max(remaining, key=mmr)
        selected.append(best)
        remaining.remove(best)
    return np.array(selected, dtype=np.int64)
