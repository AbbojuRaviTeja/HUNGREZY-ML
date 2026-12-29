"""Candidate-level features for the learning-to-rank stage.

One row per (request, candidate). The candidates and every model score come from the hybrid
engine's candidate pool, so the ranker reorders exactly what the weighted blend would.

    feature                 source                                        missing
    content, cf, mf, ...    each component, normalised within the pool    NaN (kept: LightGBM
                            (the blend's own inputs)                       learns a direction)
    content_raw, cf_raw,    raw component scores: the per-pool min-max    NaN
    mf_raw, popularity_raw  hides how confident a model is overall
    n_sources               how many candidate sources nominated it
    stars_train             mean TRAIN rating of the restaurant           NaN if never rated
    log_reviews_train       log(1 + TRAIN interactions)                   0
    item_days_since_last    days from its last TRAIN interaction to the   NaN
                            cutoff (is it still active?)
    distance_km             haversine from the user's location            NaN without location
    user_log_activity       log(1 + the user's interactions)
    user_days_since_last    days from the user's last interaction to the  NaN for new users
                            cutoff (interaction recency)

Price, cuisine and rating compatibility are among the components (`price`, `cuisine`,
`rating`), as is distance decay (`geo`).

LEAKAGE RULE: every feature is computed from data strictly before `FeatureStore.cutoff`.
Labels must come from on or after it; `check_label_window` enforces the order. Yelp's
`stars` / `review_count` columns are an end-of-data snapshot and are never used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hungrezy_ml.recsys.candidates import CandidatePool, UserContext
from hungrezy_ml.recsys.context import haversine_km
from hungrezy_ml.recsys.hybrid_engine import HybridRecommender
from hungrezy_ml.recsys.ltr import LeakageError

RAW_COMPONENTS = ("content", "cf", "mf", "popularity")
EXTRA_FEATURES = [
    "n_sources",
    "stars_train",
    "log_reviews_train",
    "item_days_since_last",
    "distance_km",
    "user_log_activity",
    "user_days_since_last",
]


@dataclass
class FeatureStore:
    """Item features fitted on interactions before `cutoff`, in catalogue order."""

    cutoff: pd.Timestamp
    stars: np.ndarray
    reviews: np.ndarray
    days_since_last: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @classmethod
    def fit(
        cls,
        interactions: pd.DataFrame,
        item_ids: pd.Index,
        cutoff: pd.Timestamp,
        lat: np.ndarray,
        lon: np.ndarray,
        *,
        time_col: str = "first_ts",
    ) -> FeatureStore:
        ts = pd.to_datetime(interactions[time_col])
        if len(ts) and ts.max() >= cutoff:
            raise LeakageError(f"feature data reaches {ts.max()}, at or after the cutoff {cutoff}")
        idx = item_ids.get_indexer(interactions["business_id"])
        keep = idx >= 0
        idx = idx[keep]
        n = len(item_ids)
        reviews = np.bincount(idx, minlength=n).astype(np.float64)
        sums = np.bincount(idx, interactions["rating"].to_numpy(float)[keep], minlength=n)
        stars = np.where(reviews > 0, sums / np.maximum(reviews, 1), np.nan)
        last = pd.Series(ts.to_numpy()[keep]).groupby(idx).max()
        days = np.full(n, np.nan)
        days[last.index.to_numpy()] = (cutoff - last).dt.total_seconds().to_numpy() / 86400
        return cls(
            cutoff=cutoff,
            stars=stars,
            reviews=reviews,
            days_since_last=days,
            lat=np.asarray(lat, dtype=np.float64),
            lon=np.asarray(lon, dtype=np.float64),
        )


def check_label_window(store: FeatureStore, label_start: pd.Timestamp) -> None:
    if label_start < store.cutoff:
        raise LeakageError(f"labels start {label_start}, before the feature cutoff {store.cutoff}")


def feature_columns(hybrid: HybridRecommender) -> list[str]:
    raw = [f"{n}_raw" for n in RAW_COMPONENTS if n in hybrid.names_]
    return list(hybrid.names_) + raw + EXTRA_FEATURES


def candidate_features(
    hybrid: HybridRecommender,
    ctx: UserContext,
    pool: CandidatePool,
    raw: np.ndarray,
    store: FeatureStore,
    *,
    user_days_since_last: float = np.nan,
) -> pd.DataFrame:
    """Feature rows for one request's candidate pool (same order as `pool.items`)."""
    items = pool.items
    normed = hybrid.normalise(raw)  # no "typical" fill: missing stays visible to the ranker
    out = {n: normed[:, j] for j, n in enumerate(hybrid.names_)}
    for n in RAW_COMPONENTS:
        if n in hybrid.names_:
            out[f"{n}_raw"] = raw[:, hybrid.names_.index(n)]
    out["n_sources"] = pool.nominated.sum(axis=1).astype(np.float64)
    out["stars_train"] = store.stars[items]
    out["log_reviews_train"] = np.log1p(store.reviews[items])
    out["item_days_since_last"] = store.days_since_last[items]
    if ctx.location is not None and items.size:
        out["distance_km"] = haversine_km(
            ctx.location[0], ctx.location[1], store.lat[items], store.lon[items]
        )
    else:
        out["distance_km"] = np.full(items.size, np.nan)
    out["user_log_activity"] = np.full(items.size, np.log1p(ctx.n_interactions))
    out["user_days_since_last"] = np.full(items.size, float(user_days_since_last))
    frame = pd.DataFrame(out)
    frame.insert(0, "item_idx", items)
    return frame
