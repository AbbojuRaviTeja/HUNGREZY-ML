"""Hybrid recommendation engine: candidates -> normalised scores -> weighted blend -> MMR.

Score of candidate i for user u, over the components m that are AVAILABLE for u:
    S(u, i) = sum_m w'_m x_m(u, i),     x_m = normalise(score_m over u's candidate pool)
with components content (C), cf (CF), mf (MF), popularity (P), geo (G) and the context
features price, cuisine, rating, time.

Weights are controlled: every w_m >= 0, and they are rescaled to sum to 1 (a point on the
simplex), so S stays on [0, 1] and two configurations are comparable. A component that
is unavailable for this request (no location -> no G, no history -> no CF / MF) is left
out and the remaining weights are rescaled to sum to 1 again: "renormalising over what
is known", stated, not silently scoring the missing part as 0.

A component available for the user but missing for ONE candidate (MF for a restaurant
with no interactions yet) follows `missing`:
    "typical"      fill with the component's median RAW score over the whole catalogue
                   (an average restaurant for that model), before normalising
    "zero"         fill with 0 after normalising (pessimistic: unknown = worst)
    "renormalize"  per candidate, rescale the weights over its known components
"typical" is the default: it neither rewards nor punishes a new restaurant for what the
model cannot know, so metadata and distance decide. The median over the candidate POOL
would be wrong: the pool holds each source's top nominations, so its median is far
above an average restaurant (when a model knows only a few candidates, an unknown one
would even inherit a top score).

Cold start and sparse users. CF and MF estimates from n interactions are noisy, so their
weights get a credibility factor (the same idea as Buhlmann credibility or Bayesian
shrinkage of a mean):
    c(n) = n / (n + k0)          w_cf <- c w_cf,  w_mf <- c w_mf
and the weight they lose moves to content and popularity in proportion to those
weights (to the other components if both are at 0; nowhere if only CF / MF are set).
n = 0 is the limit c = 0: a new user is ranked by onboarding preferences
(content) and popularity (plus geo and context, if known). k0 is the number of
interactions at which CF / MF get half their configured weight.

New restaurants are reached through the content and geo sources (their metadata and
location are known), while CF / MF are "missing" for them under the policy above.

Weight tuning (tune_weights): on the VALIDATION window, maximise mean NDCG@k over users
by exhaustive search of a simplex grid (step 0.1 over 5 components = 1001 points) or by
coordinate ascent for more components. Candidate pools and their normalised scores are
computed once; each weight vector is then one batched matrix product.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from hungrezy_ml.recsys.candidates import (
    CandidatePool,
    Scorer,
    UserContext,
    generate,
    merge_candidates,
)
from hungrezy_ml.recsys.context import haversine_km, mmr_select, pairwise_similarity
from hungrezy_ml.recsys.normalization import Method, PercentileNormalizer, normalize

Missing = Literal["typical", "zero", "renormalize"]
CORE = ("content", "cf", "mf", "popularity", "geo")
CONTEXT = ("price", "cuisine", "rating", "time")
COLLABORATIVE = ("cf", "mf")
# Untuned starting point, close to the hand-set blend the service used before (ALS 0.5,
# content 0.3, popularity 0.2, then 20 % distance and 15 % time). Tune with
# evaluation/hybrid_study.py on real data.
DEFAULT_WEIGHTS = {
    "content": 0.20,
    "cf": 0.10,
    "mf": 0.30,
    "popularity": 0.15,
    "geo": 0.15,
    "price": 0.03,
    "cuisine": 0.02,
    "rating": 0.0,
    "time": 0.05,
}


def simplex(weights: Mapping[str, float]) -> dict[str, float]:
    """Validate (finite, >= 0, not all 0) and rescale to sum 1."""
    w = {k: float(v) for k, v in weights.items()}
    if any(not np.isfinite(v) or v < 0 for v in w.values()):
        raise ValueError("weights must be finite and >= 0")
    total = sum(w.values())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return {k: v / total for k, v in w.items()}


@dataclass
class HybridConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    normalization: Method = "minmax"
    missing: Missing = "typical"
    candidates_per_source: int = 100
    sparse_k0: float = 5.0
    sparse_below: int = 5  # users with fewer interactions are labelled "sparse_user"
    mmr_lambda: float = 1.0
    mmr_pool: int = 50
    # With a location and no radius, places farther than this are not eligible: an
    # additive blend alone would let a famous place 1000 km away outrank the ones nearby.
    max_distance_km: float | None = 100.0

    def __post_init__(self) -> None:
        self.weights = simplex(self.weights)
        if self.missing not in ("typical", "zero", "renormalize"):
            raise ValueError(f"unknown missing policy {self.missing!r}")
        if self.candidates_per_source < 1 or self.mmr_pool < 1:
            raise ValueError("candidates_per_source and mmr_pool must be >= 1")
        if self.sparse_k0 < 0 or not 0.0 <= self.mmr_lambda <= 1.0:
            raise ValueError("need sparse_k0 >= 0 and mmr_lambda in [0, 1]")
        if self.max_distance_km is not None and self.max_distance_km <= 0:
            raise ValueError("max_distance_km must be positive (or None)")

    def as_dict(self) -> dict:
        return {
            "weights": self.weights,
            "normalization": self.normalization,
            "missing": self.missing,
            "candidates_per_source": self.candidates_per_source,
            "sparse_k0": self.sparse_k0,
            "mmr_lambda": self.mmr_lambda,
            "mmr_pool": self.mmr_pool,
            "max_distance_km": self.max_distance_km,
        }


def credibility(n: np.ndarray | int, k0: float) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64)
    return np.ones_like(n) if k0 == 0 else n / (n + k0)


def effective_weights(
    base: np.ndarray, names: Sequence[str], n_interactions: np.ndarray, k0: float
) -> np.ndarray:
    """(U, m) weights after the cold-start shift, for U users with n interactions each."""
    base = np.asarray(base, dtype=np.float64)
    c = credibility(np.atleast_1d(n_interactions), k0)[:, None]
    collab = np.array([nm in COLLABORATIVE for nm in names])
    receivers = np.array([nm in ("content", "popularity") for nm in names])
    w = np.tile(base, (c.shape[0], 1))
    lost = (w * collab * (1.0 - c)).sum(axis=1, keepdims=True)
    w = np.where(collab, w * c, w)
    rec = base * receivers
    if rec.sum() <= 0:  # content and popularity are off: spread over the other components
        rec = base * ~collab
    if rec.sum() <= 0:  # only CF / MF configured: nothing to fall back to, keep as is
        return np.tile(base, (c.shape[0], 1))
    return w + lost * (rec / rec.sum())[None, :]


def blend(
    x: np.ndarray, weights: np.ndarray, missing: Missing = "typical"
) -> tuple[np.ndarray, np.ndarray]:
    """Blend normalised scores x (n, m) with weights (m,). Returns (scores, weights used).

    Columns that are all NaN are unavailable: their weight is dropped and the rest
    rescaled to sum 1. If nothing is available, every score is 0. With "typical", fill
    the raw scores first (fill_typical); any NaN left is treated as 0.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).copy()
    if x.ndim != 2 or x.shape[1] != w.size:
        raise ValueError("x must be (n, m) with one weight per column")
    if missing not in ("typical", "zero", "renormalize"):
        raise ValueError(f"unknown missing policy {missing!r}")
    avail = ~np.all(np.isnan(x), axis=0) if x.shape[0] else np.zeros(w.size, dtype=bool)
    w = np.where(avail, w, 0.0)
    if w.sum() <= 0:
        return np.zeros(x.shape[0]), w
    w = w / w.sum()
    known = ~np.isnan(x)
    if missing == "renormalize":
        num = np.where(known, x, 0.0) @ w
        den = known.astype(np.float64) @ w
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0), w
    return np.where(known, x, 0.0) @ w, w


def fill_typical(raw: np.ndarray, typical: np.ndarray | None) -> np.ndarray:
    """Replace NaN in available columns with that column's catalogue-wide median."""
    if typical is None:
        return raw
    avail = ~np.all(np.isnan(raw), axis=0) if raw.shape[0] else np.zeros(raw.shape[1], bool)
    fill = np.where(avail & np.isfinite(typical), typical, np.nan)
    return np.where(np.isnan(raw), fill[None, :], raw)


@dataclass
class HybridResult:
    items: np.ndarray  # recommended item indices, best first
    scores: np.ndarray  # blended score of each
    strategy: str
    weights: dict[str, float]  # weights actually used (after cold start / availability)
    components: pd.DataFrame  # normalised component scores of the returned items
    nominated_by: list[list[str]]  # which sources nominated each returned item
    pool_size: int


class HybridRecommender:
    """Combine scorers (sources and context features) into one ranked list per user."""

    def __init__(
        self,
        scorers: Mapping[str, Scorer],
        config: HybridConfig | None = None,
        *,
        n_items: int,
        item_tags: Sequence[set[str]] | None = None,
        item_factors: np.ndarray | None = None,
        lat: np.ndarray | None = None,
        lon: np.ndarray | None = None,
        names: Sequence[object] | None = None,
        references: Mapping[str, PercentileNormalizer] | None = None,
    ) -> None:
        self.scorers = dict(scorers)
        self.config = config or HybridConfig()
        self.n_items = n_items
        self.names_ = [n for n in self.config.weights if n in self.scorers]
        if not self.names_:
            raise ValueError("no configured weight matches a scorer")
        self.sim_kw = {
            "tags": item_tags,
            "factors": item_factors,
            "lat": lat,
            "lon": lon,
            "names": names,
        }
        self.references = dict(references or {})
        if self.config.normalization == "percentile":
            missing_refs = [
                n for n in self.names_ if n not in self.references and not self.scorers[n].bounded
            ]
            if missing_refs:
                raise ValueError(f"percentile normalisation needs references for {missing_refs}")

    # -------------------------------------------------------------- pool

    def _eligible(self, ctx: UserContext, eligible: np.ndarray | None) -> np.ndarray:
        e = np.ones(self.n_items, dtype=bool) if eligible is None else eligible.astype(bool).copy()
        if e.size != self.n_items:
            raise ValueError("eligible must have one entry per item")
        e[ctx.exclude_items] = False
        e[ctx.history_items] = False  # already visited: never recommended back
        limit = ctx.radius_km if ctx.radius_km is not None else self.config.max_distance_km
        lat, lon = self.sim_kw["lat"], self.sim_kw["lon"]
        if ctx.location is not None and limit is not None and lat is not None and lon is not None:
            d = haversine_km(ctx.location[0], ctx.location[1], lat, lon)
            e &= ~(d > limit)  # unknown coordinates stay eligible
        return e

    def pool(
        self, ctx: UserContext, eligible: np.ndarray | None = None
    ) -> tuple[CandidatePool, np.ndarray]:
        """Merged candidates and their RAW scores (n, m) for every configured component.

        Every configured source nominates, even at weight 0, so that weight tuning sees
        the candidates a source would bring if it were given weight.
        """
        e = self._eligible(ctx, eligible)
        full = {n: self.scorers[n].scores(ctx) for n in self.names_}
        nominating = [
            generate(_Fixed(n, full[n]), ctx, self.config.candidates_per_source, e)
            for n in self.names_
            if self.scorers[n].nominates and full[n] is not None
        ]
        pool = merge_candidates(nominating)
        pool.typical = np.array(
            [
                np.nanmedian(full[n])
                if full[n] is not None and np.isfinite(full[n]).any()
                else np.nan
                for n in self.names_
            ]
        )
        raw = np.full((len(pool), len(self.names_)), np.nan)
        for j, n in enumerate(self.names_):
            if full[n] is not None and len(pool):
                raw[:, j] = full[n][pool.items]
        return pool, raw

    def prepare(self, raw: np.ndarray, pool: CandidatePool) -> np.ndarray:
        """Apply the "typical" fill (it acts on raw scores, before normalising)."""
        return fill_typical(raw, pool.typical) if self.config.missing == "typical" else raw

    def normalise(self, raw: np.ndarray) -> np.ndarray:
        out = np.full(raw.shape, np.nan)
        for j, n in enumerate(self.names_):
            method = self.config.normalization
            if method == "percentile" and n not in self.references:
                method = "none"  # bounded score without a reference: already on 0..1
            out[:, j] = normalize(raw[:, j], method, reference=self.references.get(n))
        return out

    def strategy(self, ctx: UserContext) -> str:
        if ctx.n_interactions == 0 and ctx.user_idx is None:
            return "new_user_onboarding" if ctx.has_preferences else "new_user_popularity"
        if ctx.n_interactions < self.config.sparse_below:
            return "sparse_user"
        return "personalized"

    def base_weights(self) -> np.ndarray:
        return np.array([self.config.weights[n] for n in self.names_])

    def user_weights(self, ctx: UserContext) -> np.ndarray:
        n = ctx.n_interactions
        if ctx.user_idx is not None:  # a trained user is not cold, whatever the history says
            n = max(n, self.config.sparse_below)
        return effective_weights(
            self.base_weights(), self.names_, np.array([n]), self.config.sparse_k0
        )[0]

    # -------------------------------------------------------------- ranking

    def recommend(
        self,
        ctx: UserContext,
        k: int = 10,
        *,
        eligible: np.ndarray | None = None,
        mmr_lambda: float | None = None,
    ) -> HybridResult:
        pool, raw = self.pool(ctx, eligible)
        return self.rank_pool(ctx, pool, raw, k, mmr_lambda=mmr_lambda)

    def rank_pool(
        self,
        ctx: UserContext,
        pool: CandidatePool,
        raw: np.ndarray,
        k: int = 10,
        *,
        mmr_lambda: float | None = None,
    ) -> HybridResult:
        """Rank an already-built pool (raw scores aligned with `names_`).

        Lets offline studies build each user's pool once and rank it under many configs.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if raw.shape != (len(pool), len(self.names_)):
            raise ValueError("raw must be (pool size, number of components)")
        lam = self.config.mmr_lambda if mmr_lambda is None else mmr_lambda
        strategy = self.strategy(ctx)
        if len(pool) == 0:
            return HybridResult(
                np.zeros(0, dtype=np.int64), np.zeros(0), strategy, {}, pd.DataFrame(), [], 0
            )
        x = self.normalise(self.prepare(raw, pool))
        s, used = blend(x, self.user_weights(ctx), self.config.missing)
        order = np.lexsort((pool.items, -s))
        if lam < 1.0:
            top = order[: max(self.config.mmr_pool, k)]
            sim = pairwise_similarity(pool.items[top], **self.sim_kw)
            order = top[mmr_select(s[top], sim, k, lam=lam)]
        order = order[:k]
        comps = pd.DataFrame(x[order], columns=self.names_, index=pool.items[order])
        nominated = [[pool.sources[m] for m in np.flatnonzero(pool.nominated[p])] for p in order]
        return HybridResult(
            items=pool.items[order],
            scores=s[order],
            strategy=strategy,
            weights={n: float(w) for n, w in zip(self.names_, used, strict=True) if w > 0},
            components=comps,
            nominated_by=nominated,
            pool_size=len(pool),
        )

    def recommend_many(
        self,
        contexts: Sequence[UserContext],
        k: int,
        *,
        eligible: np.ndarray | None = None,
        mmr_lambda: float | None = None,
    ) -> np.ndarray:
        """(len(contexts), k) item indices, padded with -1 (for offline metrics)."""
        out = np.full((len(contexts), k), -1, dtype=np.int64)
        for r, ctx in enumerate(contexts):
            items = self.recommend(ctx, k, eligible=eligible, mmr_lambda=mmr_lambda).items
            out[r, : items.size] = items
        return out


class _Fixed(Scorer):
    """Wraps an already-computed score vector, so each scorer runs once per request."""

    def __init__(self, name: str, s: np.ndarray | None) -> None:
        self.name, self._s = name, s

    def scores(self, ctx: UserContext) -> np.ndarray | None:
        return self._s


# ------------------------------------------------------------------ tuning


@dataclass
class TuningData:
    """Normalised pools for many users, padded to one array for batched evaluation."""

    x: np.ndarray  # (U, n, m) normalised scores, NaN = missing (or padding)
    valid: np.ndarray  # (U, n) real candidate (not padding)
    relevant: np.ndarray  # (U, n) candidate is a held-out positive
    n_relevant: np.ndarray  # (U,) held-out positives in total (also outside the pool)
    n_interactions: np.ndarray  # (U,)
    names: list[str]

    @property
    def candidate_recall(self) -> float:
        tot = self.n_relevant.sum()
        return float(self.relevant.sum() / tot) if tot else float("nan")


def tuning_data(
    hybrid: HybridRecommender,
    contexts: Sequence[UserContext],
    relevant_items: Sequence[np.ndarray],
    *,
    eligible: np.ndarray | None = None,
    pools: Sequence[tuple[CandidatePool, np.ndarray]] | None = None,
) -> TuningData:
    """Normalised pools for tuning. `pools`: precomputed (pool, raw) per context."""
    if pools is None:
        pools = [hybrid.pool(ctx, eligible) for ctx in contexts]
    normed, rel, counts = [], [], []
    for ctx, rel_items, (pool, raw) in zip(contexts, relevant_items, pools, strict=True):
        normed.append(hybrid.normalise(hybrid.prepare(raw, pool)))
        rel.append(np.isin(pool.items, rel_items))
        counts.append(
            ctx.n_interactions
            if ctx.user_idx is None
            else max(ctx.n_interactions, hybrid.config.sparse_below)
        )
    m = len(hybrid.names_)
    n = max((p.shape[0] for p in normed), default=0)
    u = len(normed)
    x = np.full((u, n, m), np.nan)
    valid = np.zeros((u, n), dtype=bool)
    relevant = np.zeros((u, n), dtype=bool)
    for r, (p, rl) in enumerate(zip(normed, rel, strict=True)):
        x[r, : p.shape[0]] = p
        valid[r, : p.shape[0]] = True
        relevant[r, : p.shape[0]] = rl
    return TuningData(
        x=x,
        valid=valid,
        relevant=relevant,
        n_relevant=np.array([len(np.unique(r)) for r in relevant_items], dtype=np.int64),
        n_interactions=np.array(counts, dtype=np.int64),
        names=list(hybrid.names_),
    )


def _fill(data: TuningData) -> tuple[np.ndarray, np.ndarray]:
    known = ~np.isnan(data.x) & data.valid[:, :, None]
    return np.where(known, data.x, 0.0), known


def evaluate_weights(
    data: TuningData,
    weights: Mapping[str, float],
    *,
    k: int = 10,
    missing: Missing = "typical",
    sparse_k0: float = 5.0,
    _cache: dict | None = None,
) -> float:
    """Mean NDCG@k over users with >= 1 held-out positive (others are skipped).

    `data` must come from tuning_data with a hybrid using the same `missing` policy
    ("typical" is applied while the data is built).
    """
    if data.x.shape[0] == 0 or data.x.shape[1] == 0:
        return 0.0
    w = np.array([weights.get(n, 0.0) for n in data.names], dtype=np.float64)
    if w.sum() <= 0:
        return 0.0
    if _cache is not None and "filled" in _cache:
        filled, known = _cache["filled"], _cache["known"]
    else:
        filled, known = _fill(data)
        if _cache is not None:
            _cache["filled"], _cache["known"] = filled, known
    wu = effective_weights(w / w.sum(), data.names, data.n_interactions, sparse_k0)  # (U, m)
    avail = known.any(axis=1)  # (U, m)
    wu = np.where(avail, wu, 0.0)
    tot = wu.sum(axis=1, keepdims=True)
    wu = np.divide(wu, tot, out=np.zeros_like(wu), where=tot > 0)
    s = np.einsum("unm,um->un", filled, wu)
    if missing == "renormalize":
        den = np.einsum("unm,um->un", known.astype(np.float64), wu)
        s = np.divide(s, den, out=np.zeros_like(s), where=den > 0)
    s = np.where(data.valid, s, -np.inf)
    kk = min(k, s.shape[1])
    # Deterministic order: score desc, then pool position (pools are sorted by item id).
    pos = np.arange(s.shape[1])
    order = np.lexsort((np.broadcast_to(pos, s.shape), -s), axis=1)[:, :kk]
    gains = np.take_along_axis(data.relevant & data.valid, order, axis=1).astype(np.float64)
    disc = 1.0 / np.log2(np.arange(2, kk + 2))
    dcg = gains @ disc
    ideal = np.array([disc[: min(int(r), kk)].sum() for r in data.n_relevant])
    users = data.n_relevant > 0
    if not users.any():
        return 0.0
    return float(np.mean(dcg[users] / ideal[users]))


def simplex_grid(m: int, step: float) -> np.ndarray:
    """All weight vectors on the m-simplex with coordinates in multiples of `step`."""
    parts = round(1.0 / step)
    if not np.isclose(parts * step, 1.0):
        raise ValueError("1 / step must be an integer")
    pts = [
        np.diff(np.r_[0, c, parts + m]) - 1  # stars and bars: m counts summing to parts
        for c in itertools.combinations(range(1, parts + m), m - 1)
    ]
    return np.array(pts, dtype=np.float64) / parts


def tune_weights(
    data: TuningData,
    *,
    tune: Sequence[str] | None = None,
    fixed: Mapping[str, float] | None = None,
    k: int = 10,
    missing: Missing = "typical",
    sparse_k0: float = 5.0,
    step: float = 0.1,
    method: Literal["grid", "coordinate"] = "grid",
    rounds: int = 3,
    start: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Search the weights of `tune` on validation; `fixed` components keep their weight.

    grid: every point of the simplex grid over `tune` (scaled into 1 - sum(fixed)).
    coordinate: from `start` (default: uniform), change one weight at a time over a grid of
    values, rescaling the others, and keep the change if NDCG@k improves; stop after
    `rounds` passes or when a pass brings no gain.
    Returns (best weights summing to 1, every evaluated point with its NDCG@k).
    """
    names = list(data.names)
    tune = [n for n in (tune or names) if n in names]
    fixed = {n: float(v) for n, v in (fixed or {}).items() if n in names and n not in tune}
    room = 1.0 - sum(fixed.values())
    if room <= 0:
        raise ValueError("fixed weights leave nothing to tune")
    cache: dict = {}
    rows = []

    def score(w: dict[str, float]) -> float:
        v = evaluate_weights(data, w, k=k, missing=missing, sparse_k0=sparse_k0, _cache=cache)
        rows.append({**{n: round(w.get(n, 0.0), 6) for n in names}, f"ndcg@{k}": v})
        return v

    if method == "grid":
        best, best_v = None, -np.inf
        for pt in simplex_grid(len(tune), step):
            w = {**fixed, **{n: room * v for n, v in zip(tune, pt, strict=True)}}
            v = score(w)
            if v > best_v + 1e-12:
                best, best_v = w, v
    elif method == "coordinate":
        if start is not None:
            st = {n: float(start.get(n, 0.0)) for n in tune}
            tot = sum(st.values())
            best = {**fixed, **{n: room * v / tot for n, v in st.items()}} if tot > 0 else None
        if start is None or best is None:
            best = {**fixed, **{n: room / len(tune) for n in tune}}
        best_v = score(best)
        values = np.arange(0.0, 1.0 + 1e-9, step)
        for _ in range(rounds):
            improved = False
            for n in tune:
                for v in values:
                    others = sum(best[o] for o in tune if o != n)
                    trial = dict(best)
                    trial[n] = v * room
                    scale = (room - trial[n]) / others if others > 0 else 0.0
                    for o in tune:
                        if o != n:
                            trial[o] = best[o] * scale
                    if sum(trial[o] for o in tune) <= 0:
                        continue
                    tv = score(trial)
                    if tv > best_v + 1e-12:
                        best, best_v, improved = trial, tv, True
            if not improved:
                break
    else:
        raise ValueError("method must be 'grid' or 'coordinate'")
    table = pd.DataFrame(rows).sort_values(f"ndcg@{k}", ascending=False, kind="stable")
    return simplex(best), table.reset_index(drop=True)
