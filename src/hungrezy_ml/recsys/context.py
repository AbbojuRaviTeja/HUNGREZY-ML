"""Context signals (location, price, cuisine taste, rating, recency) and MMR diversity.

Haversine distance between (lat1, lon1) and (lat2, lon2), in radians, Earth radius R:
    a = sin^2(dlat/2) + cos(lat1) cos(lat2) sin^2(dlon/2)
    d = 2 R atan2(sqrt(a), sqrt(1 - a))
(the same value as 2 R arcsin(sqrt a); atan2 stays accurate when a is close to 1). The
Earth is treated as a sphere of mean radius 6371.0088 km: under 0.5 % from WGS84.

Distance decay, d in KILOMETRES, tau in kilometres:
    exponential  G = exp(-d / tau)          G(tau) = 0.37, half-value at d = tau ln 2
    gaussian     G = exp(-(d / tau)^2 / 2)  flat near the user, then falls fast
    inverse      G = 1 / (1 + d / tau)      heavy tail: far places never reach ~0
How to choose tau: if users travel distances ~ Exponential(tau) from home, the maximum
likelihood estimate is the mean distance, and median / ln 2 is a robust alternative
(a few trips to another city drag the mean, not the median). `estimate_tau` computes both
from where users actually went, measured from a home estimated on EARLIER visits only.
Yelp users have no home address, so home = the coordinate-wise median of their past
restaurants; the app sends the real location instead.

Price compatibility: 1 - min_l |p_item - l| / 3 over the user's preferred levels l on
Yelp's 1..4 scale. Unknown price or no preference -> NaN (missing, handled by the blender).

Cuisine affinity from history (weights w_j, e.g. recency-decayed) plus onboarding picks,
each pick counting as `onboarding_weight` pseudo-visits:
    a_c = (sum_j w_j 1[c in C_j] + m 1[c picked]) / (sum_j w_j + m |picked|)
    cuisine score of item i = max_{c in C_i} a_c           (NaN if there is no evidence)
Recency weight of a past interaction: 2^(-age / half_life).
Rating: Bayesian average (n stars + m prior) / (n + m), rescaled from 1..5 to 0..1.

MMR diversity re-ranking (Carbonell & Goldstein 1998): build the list greedily:
    next = argmax_{i not in S} [ lambda * rel(i) - (1 - lambda) * max_{j in S} sim(i, j) ]
lambda = 1 is pure relevance; lower lambda trades relevance for variety. With a
precomputed n x n similarity matrix the whole selection costs O(n k).
"Nearly identical" restaurants (two branches of a chain, or the same cuisine on the same
block) are caught by `pairwise_similarity`: same normalised name -> 1, otherwise a
weighted mean of cuisine Jaccard, embedding cosine and closeness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal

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
    a = np.clip(a, 0.0, 1.0)
    return 2 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


DEFAULT_TAU_KM = 5.0  # used until estimate_tau has been run on real data
Decay = Literal["exponential", "gaussian", "inverse"]


def distance_decay(
    distance_km: np.ndarray, tau_km: float = DEFAULT_TAU_KM, kind: Decay = "exponential"
) -> np.ndarray:
    """G in (0, 1], 1 at the user's location. NaN distance (unknown) stays NaN."""
    if tau_km <= 0:
        raise ValueError("tau_km must be positive")
    x = np.asarray(distance_km, dtype=np.float64) / tau_km
    if np.any(x[~np.isnan(x)] < 0):
        raise ValueError("distances must be >= 0")
    if kind == "exponential":
        return np.exp(-x)
    if kind == "gaussian":
        return np.exp(-0.5 * x**2)
    if kind == "inverse":
        return 1.0 / (1.0 + x)
    raise ValueError(f"unknown decay {kind!r}")


def distance_relevance(distance_km: np.ndarray, scale_km: float = DEFAULT_TAU_KM) -> np.ndarray:
    if scale_km <= 0:
        raise ValueError("scale_km must be positive")
    return np.exp(-np.asarray(distance_km, dtype=np.float64) / scale_km)


def home_location(
    lats: np.ndarray, lons: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float] | None:
    """Robust "home" of a user: weighted coordinate-wise median of places they went.

    Fine at city scale (it ignores the sphere); one trip abroad cannot move it, unlike the
    mean. None when there are no coordinates.
    """
    lat, lon = np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)
    w = np.ones(lat.size) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & (w > 0)
    if not ok.any():
        return None

    def wmedian(v: np.ndarray, ww: np.ndarray) -> float:
        order = np.argsort(v, kind="stable")
        v, ww = v[order], ww[order]
        cum = np.cumsum(ww)
        return float(v[np.searchsorted(cum, 0.5 * cum[-1])])

    return wmedian(lat[ok], w[ok]), wmedian(lon[ok], w[ok])


def estimate_tau(distances_km: np.ndarray) -> dict[str, float]:
    """NAIVE tau: mean (exponential MLE) and median / ln 2 of observed travel distances.

    Biased upward as a visit-propensity estimate: the ring of restaurants at distance d
    grows with d, so even with P(visit) ~ exp(-d / tau) per restaurant, observed distances
    follow roughly d exp(-d / tau) (mean 2 tau). Use fit_distance_decay for the kernel;
    this one describes how far people travel.
    """
    d = np.asarray(distances_km, dtype=np.float64)
    d = d[np.isfinite(d) & (d >= 0)]
    if d.size == 0:
        raise ValueError("no finite distances")
    med = float(np.median(d))
    return {
        "n": int(d.size),
        "tau_mle_km": float(d.mean()),
        "tau_median_km": med / np.log(2) if med > 0 else float(d.mean()),
        "median_km": med,
        "p90_km": float(np.quantile(d, 0.9)),
    }


def _log_kernel(d: np.ndarray, tau: float, kind: Decay) -> np.ndarray:
    x = d / tau
    if kind == "exponential":
        return -x
    if kind == "gaussian":
        return -0.5 * x**2
    if kind == "inverse":
        return -np.log1p(x)
    raise ValueError(f"unknown decay {kind!r}")


def fit_distance_decay(
    user_lat: np.ndarray,
    user_lon: np.ndarray,
    visit_items: np.ndarray,
    item_lat: np.ndarray,
    item_lon: np.ndarray,
    *,
    users: np.ndarray | None = None,
    order: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    use: np.ndarray | None = None,
    kind: Decay = "exponential",
    max_visits: int = 2000,
    seed: int = 0,
    chunk: int = 256,
) -> dict[str, float]:
    """tau by maximum likelihood of a distance-only choice model (conditional logit).

    Each visit v by a user at x_v is a choice among the restaurants C_v, with
        P(v chose i) = G(d_vi; tau) / sum_{j in C_v} G(d_vj; tau),
    so log L(tau) = sum_v [log G(d_v,chosen) - log sum_{j in C_v} G(d_vj)]. Unlike the
    naive estimate, the denominator accounts for how many restaurants lie at each distance.

    Choice set: all restaurants, minus (when `users` and `order` are given) the ones the
    same user already visited EARLIER. That is the Plackett-Luce form, needed because the
    data holds each (user, restaurant) pair once: nearby places get "used up", so later
    visits look farther away, which biases tau upward if they stay in the choice set.
    strata (one label per restaurant, e.g. its main cuisine): compare each visit only with
    restaurants of the chosen one's stratum. This controls for taste: someone who wants
    sushi chooses among sushi places, which are sparser, so the nearest acceptable place
    is farther than the nearest restaurant. Without it, tau is biased upward.
    use (boolean per visit): only these visits enter the likelihood; the others still
    count as "already visited" for later ones (e.g. pass training visits with use=False).
    Returns tau, the mean log-likelihood per visit (comparable across `kind`: all have one
    parameter) and the number of visits used (a seeded sample of at most max_visits).
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    ulat, ulon = np.asarray(user_lat, float), np.asarray(user_lon, float)
    vis = np.asarray(visit_items, dtype=np.int64)
    ilat, ilon = np.asarray(item_lat, float), np.asarray(item_lon, float)
    ok_items = np.isfinite(ilat) & np.isfinite(ilon)
    item_pos = np.cumsum(ok_items) - 1  # item index -> column among usable items
    ok = np.isfinite(ulat) & np.isfinite(ulon) & ok_items[vis]
    usable = ok if use is None else ok & np.asarray(use, dtype=bool)
    idx = np.flatnonzero(usable)
    if idx.size == 0:
        raise ValueError("no usable visits")
    earlier: dict[int, np.ndarray] = {}
    if users is not None and order is not None:
        users, order = np.asarray(users), np.asarray(order)
        ranked = np.lexsort((order, users))
        prev_user, seen_cols = None, []
        for v in ranked:
            if users[v] != prev_user:
                prev_user, seen_cols = users[v], []
            if ok_items[vis[v]]:
                earlier[int(v)] = np.array(seen_cols, dtype=np.int64)
                seen_cols = [*seen_cols, int(item_pos[vis[v]])]
    if idx.size > max_visits:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_visits, replace=False))
    la, lo = ilat[ok_items], ilon[ok_items]
    chosen = item_pos[vis[idx]]
    blocks = []
    for s in range(0, idx.size, chunk):
        b = idx[s : s + chunk]
        d = haversine_km(ulat[b, None], ulon[b, None], la[None, :], lo[None, :])
        mask = np.ones(d.shape, dtype=bool)
        if strata is not None:
            st = np.asarray(strata)[ok_items]
            mask &= st[None, :] == st[chosen[s : s + chunk]][:, None]
        for r, v in enumerate(b):
            prev = earlier.get(int(v))
            if prev is not None and prev.size:
                mask[r, prev] = False
        blocks.append((d, d[np.arange(b.size), chosen[s : s + chunk]], mask))

    def nll(log_tau: float) -> float:
        tau = float(np.exp(log_tau))
        total = 0.0
        for d, dc, mask in blocks:
            lk = np.where(mask, _log_kernel(d, tau, kind), -np.inf)
            total += float(np.sum(_log_kernel(dc, tau, kind) - logsumexp(lk, axis=1)))
        return -total / idx.size

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(500.0)), method="bounded")
    return {
        "kind": kind,
        "tau_km": float(np.exp(res.x)),
        "mean_log_lik": -float(res.fun),
        "n": int(idx.size),
    }


def price_compatibility(item_price: np.ndarray, user_levels: Iterable[int]) -> np.ndarray:
    """1 - distance to the nearest preferred level / 3. Unknown on either side -> NaN."""
    p = np.asarray(item_price, dtype=np.float64)
    levels = np.array([lv for lv in user_levels if 1 <= lv <= 4], dtype=np.float64)
    if levels.size == 0:
        return np.full(p.shape, np.nan)
    gap = np.min(np.abs(p[..., None] - levels), axis=-1)
    return np.clip(1.0 - gap / 3.0, 0.0, 1.0)  # NaN price -> NaN gap -> NaN


def recency_weights(age_days: np.ndarray, half_life_days: float) -> np.ndarray:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    age = np.maximum(np.asarray(age_days, dtype=np.float64), 0.0)  # future -> age 0
    return 0.5 ** (age / half_life_days)


def cuisine_affinity(
    item_cuisines: Sequence[set[str]],
    history_items: np.ndarray,
    history_weights: np.ndarray | None = None,
    picked: Iterable[str] = (),
    *,
    onboarding_weight: float = 2.0,
) -> dict[str, float]:
    """a_c: weighted share of the user's evidence that involves cuisine c (lower-cased)."""
    items = np.asarray(history_items, dtype=np.int64)
    w = np.ones(items.size) if history_weights is None else np.asarray(history_weights, float)
    picks = {c.lower() for c in picked}
    num: dict[str, float] = {}
    for i, wi in zip(items, w, strict=True):
        for c in item_cuisines[int(i)]:
            num[c] = num.get(c, 0.0) + float(wi)
    for c in picks:
        num[c] = num.get(c, 0.0) + onboarding_weight
    den = float(w.sum()) + onboarding_weight * len(picks)
    return {c: v / den for c, v in num.items()} if den > 0 else {}


def cuisine_scores(item_cuisines: Sequence[set[str]], affinity: dict[str, float]) -> np.ndarray:
    """max affinity over each item's cuisines; NaN for every item if there is no evidence."""
    if not affinity:
        return np.full(len(item_cuisines), np.nan)
    return np.array([max((affinity.get(c, 0.0) for c in cs), default=0.0) for cs in item_cuisines])


def rating_score(
    stars: np.ndarray, review_count: np.ndarray, *, m: float = 20.0, prior: float | None = None
) -> np.ndarray:
    """Bayesian-average stars on 0..1. Unknown stars -> NaN."""
    s = np.asarray(stars, dtype=np.float64)
    n = np.nan_to_num(np.asarray(review_count, dtype=np.float64), nan=0.0)
    ok = ~np.isnan(s)
    c = (
        prior
        if prior is not None
        else (float(np.average(s[ok], weights=n[ok] + 1e-9)) if ok.any() else 3.0)
    )
    bayes = (n * s + m * c) / (n + m)
    return np.where(ok, (bayes - 1.0) / 4.0, np.nan)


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


def _norm_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip() if isinstance(name, str) else ""


def pairwise_similarity(
    items: np.ndarray,
    *,
    tags: Sequence[set[str]] | None = None,
    factors: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    names: Sequence[object] | None = None,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    near_km: float = 1.0,
) -> np.ndarray:
    """n x n similarity in [0, 1] of the candidate `items` for MMR.

    weights = (cuisine Jaccard, embedding cosine clipped at 0, closeness exp(-d / near_km));
    components without data are left out of the weighted mean. Same name -> 1 (a chain).
    """
    idx = np.asarray(items, dtype=np.int64)
    n = idx.size
    parts: list[tuple[float, np.ndarray]] = []
    if tags is not None and weights[0] > 0:
        t = [tags[int(i)] for i in idx]
        jac = np.array([[jaccard(a, b) for b in t] for a in t]) if n else np.zeros((0, 0))
        parts.append((weights[0], jac))
    if factors is not None and weights[1] > 0:
        q = np.asarray(factors, dtype=np.float64)[idx]
        norms = np.linalg.norm(q, axis=1)
        norms[norms == 0] = 1.0
        u = q / norms[:, None]
        parts.append((weights[1], np.clip(u @ u.T, 0.0, 1.0)))
    if lat is not None and lon is not None and weights[2] > 0:
        la, lo = np.asarray(lat, float)[idx], np.asarray(lon, float)[idx]
        d = haversine_km(la[:, None], lo[:, None], la[None, :], lo[None, :])
        parts.append((weights[2], np.nan_to_num(np.exp(-d / near_km), nan=0.0)))
    sim = sum(w * m for w, m in parts) / sum(w for w, _ in parts) if parts else np.zeros((n, n))
    if names is not None:
        nm = np.array([_norm_name(names[int(i)]) for i in idx], dtype=object)
        same = (nm[:, None] == nm[None, :]) & (nm[:, None] != "")
        sim = np.where(same, 1.0, sim)
    sim = np.array(sim, dtype=np.float64)
    np.fill_diagonal(sim, 1.0)
    return sim


def mmr_select(relevance: np.ndarray, similarity: np.ndarray, k: int, *, lam: float) -> np.ndarray:
    """Positions (into the candidate list) chosen by MMR, in order. Ties: earlier position.

    relevance is min-max scaled to [0, 1] first, so it is on the similarity's scale.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    rel = np.asarray(relevance, dtype=np.float64)
    n = rel.size
    if similarity.shape != (n, n):
        raise ValueError("similarity must be n x n for n candidates")
    span = np.ptp(rel) if n else 0.0
    rel = (rel - rel.min()) / span if span > 0 else np.zeros(n)
    chosen: list[int] = []
    max_sim = np.zeros(n)
    free = np.ones(n, dtype=bool)
    for _ in range(min(k, n)):
        gain = np.where(free, lam * rel - (1.0 - lam) * max_sim, -np.inf)
        best = int(np.argmax(gain))  # argmax returns the first maximum: stable ties
        chosen.append(best)
        free[best] = False
        max_sim = np.maximum(max_sim, similarity[best])
    return np.array(chosen, dtype=np.int64)
