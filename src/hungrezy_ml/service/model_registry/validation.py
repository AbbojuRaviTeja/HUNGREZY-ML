"""Data checks on a loaded bundle, run before it is allowed to serve.

A bundle that unpickles fine can still be wrong: shapes that disagree (a matrix built with a
different encoder), NaN / inf factors from a diverged fit, duplicate ids, ratings outside
1..5. Serving it would produce garbage or crash on some requests, so it is rejected at load
time instead, and the registry falls back to the previous good version.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hungrezy_ml.recsys.hybrid_engine import HybridConfig

REQUIRED_COLUMNS = (
    "business_id",
    "name",
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "price_range",
    "cuisines",
)


class BundleValidationError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def _finite(name: str, a: Any, problems: list[str]) -> None:
    arr = np.asarray(a.data if hasattr(a, "data") and hasattr(a, "nnz") else a, dtype=float)
    if arr.size and not np.isfinite(arr).all():
        problems.append(f"{name} has NaN or infinite values")


def _range(name: str, values, lo: float, hi: float, problems: list[str]) -> None:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size and ((v < lo).any() or (v > hi).any()):
        problems.append(f"{name} outside [{lo}, {hi}]")


def check_bundle(bundle) -> list[str]:
    """Every problem found (empty list = good)."""
    problems: list[str] = []
    items = bundle.items
    n_users, n_items = len(bundle.user_ids), len(items)
    missing = [c for c in REQUIRED_COLUMNS if c not in items.columns]
    if missing:
        return [f"items table lacks columns {missing}"]
    ids = items["business_id"]
    if ids.isna().any():
        problems.append("items have null business_id")
    if ids.duplicated().any():
        problems.append("duplicate business_id in items")
    if len(set(bundle.user_ids)) != n_users:
        problems.append("duplicate user ids")
    if n_items == 0:
        problems.append("empty catalogue")
    if bundle.train.shape != (n_users, n_items):
        problems.append(f"train matrix {bundle.train.shape} != ({n_users}, {n_items})")
    _finite("train ratings", bundle.train, problems)
    _range("train ratings", bundle.train.data, 1.0, 5.0, problems)

    _range(
        "latitude",
        items["latitude"].astype("Float64").to_numpy(float, na_value=np.nan),
        -90,
        90,
        problems,
    )
    _range(
        "longitude",
        items["longitude"].astype("Float64").to_numpy(float, na_value=np.nan),
        -180,
        180,
        problems,
    )
    _range(
        "stars", items["stars"].astype("Float64").to_numpy(float, na_value=np.nan), 1, 5, problems
    )
    _range(
        "price_range",
        items["price_range"].astype("Float64").to_numpy(float, na_value=np.nan),
        1,
        4,
        problems,
    )
    rc = items["review_count"].astype("Float64").to_numpy(float, na_value=np.nan)
    _range("review_count", rc, 0, np.inf, problems)

    als = bundle.als
    if als.item_factors_.shape[0] != n_items:
        problems.append("ALS item factors do not match the catalogue")
    if als.user_factors_.shape[0] < n_users:
        problems.append("ALS has fewer user factors than users")
    _finite("ALS user factors", als.user_factors_, problems)
    _finite("ALS item factors", als.item_factors_, problems)
    if bundle.content.item_vectors_.shape[0] != n_items:
        problems.append("content vectors do not match the catalogue")
    pop = bundle.popularity.item_scores_
    if len(pop) != n_items:
        problems.append("popularity scores do not match the catalogue")
    _finite("popularity scores", pop, problems)
    knn = getattr(bundle, "knn", None)
    if knn is not None:
        if knn.sim_.shape != (n_items, n_items):
            problems.append("item-KNN similarity does not match the catalogue")
        _finite("item-KNN similarities", knn.sim_, problems)
    cfg = getattr(bundle, "hybrid", None)
    if cfg:
        try:
            HybridConfig(**cfg)
        except (TypeError, ValueError) as e:
            problems.append(f"invalid hybrid config: {e}")
    return problems


def validate_bundle(bundle) -> None:
    problems = check_bundle(bundle)
    if problems:
        raise BundleValidationError(problems)
