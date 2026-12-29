"""Score normalisation for blending models with different scales, with missing scores.

A missing score is NaN and stays NaN: "this model cannot score this restaurant" (a new
restaurant for collaborative filtering, no location for the geographic score). It is
never silently turned into 0, which would read as "the model thinks it is the worst".
What to do with missing values is the blender's explicit decision (recsys/hybrid_engine.py).

Every method maps one model's scores over ONE candidate list to [0, 1], higher = better.

min-max      x' = (x - min) / (max - min)
    Keeps the relative gaps. Sensitive to outliers (one huge score squashes the rest
    toward 0) and to the list's composition: the best candidate always gets 1, even when
    the model is lukewarm about all of them.
rank         x' = 1 - r / (n - 1),  r = 0-based rank among the n valid scores (ties averaged)
    Robust to outliers and scale, but throws the gaps away: a near-tie and a landslide
    both become a step of 1 / (n - 1).
percentile   x' = F_ref(x),  the mid-distribution function of a REFERENCE sample of the
    model's scores, fitted once (e.g. on training-period scores):
        F(x) = (#{ref < x} + 0.5 #{ref = x}) / n_ref
    The only method whose output means the same thing in every request: 0.9 is "better
    than 90 % of what this model usually outputs", whether the list has 5 candidates or
    500 and whether the model likes them or not. It needs a reference fitted on data from
    before the evaluation window (no leakage).
z-score      x' = (x - mean) / std  (not bounded; kept for comparison)

Constant scores (max = min, or a single valid score) carry no ranking information. They
map to NEUTRAL = 0.5, the middle of the scale, so a model that cannot tell candidates
apart neither lifts nor sinks the whole list relative to models that can.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import rankdata

Method = Literal["minmax", "rank", "percentile", "zscore", "none"]
NEUTRAL = 0.5


def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return a[None, :].copy(), True
    if a.ndim != 2:
        raise ValueError("scores must be 1-D or 2-D (rows normalised independently)")
    return a.copy(), False


def _out(a: np.ndarray, squeeze: bool) -> np.ndarray:
    return a[0] if squeeze else a


def _check_values(a: np.ndarray) -> None:
    if np.isinf(a).any():
        raise ValueError("scores contain +-inf; use NaN for missing")


def minmax(scores: np.ndarray) -> np.ndarray:
    a, squeeze = _as_2d(scores)
    _check_values(a)
    valid = ~np.isnan(a)
    has = valid.any(axis=1, keepdims=True)
    lo = np.where(has, np.nanmin(np.where(valid, a, np.inf), axis=1, keepdims=True), 0.0)
    hi = np.where(has, np.nanmax(np.where(valid, a, -np.inf), axis=1, keepdims=True), 0.0)
    span = hi - lo
    out = np.where(span > 0, (a - lo) / np.where(span > 0, span, 1.0), NEUTRAL)
    return _out(np.where(valid, out, np.nan), squeeze)


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    a, squeeze = _as_2d(scores)
    _check_values(a)
    out = np.full(a.shape, np.nan)
    for r in range(a.shape[0]):
        valid = ~np.isnan(a[r])
        n = int(valid.sum())
        if n == 0:
            continue
        if n == 1:
            out[r, valid] = NEUTRAL
            continue
        rank = rankdata(-a[r, valid], method="average") - 1.0  # 0 = best
        out[r, valid] = 1.0 - rank / (n - 1)
    return _out(out, squeeze)


def zscore(scores: np.ndarray) -> np.ndarray:
    a, squeeze = _as_2d(scores)
    _check_values(a)
    valid = ~np.isnan(a)
    n = valid.sum(axis=1, keepdims=True)
    mu = np.where(n > 0, np.nansum(a, axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
    var = np.where(valid, (a - mu) ** 2, 0.0).sum(axis=1, keepdims=True) / np.maximum(n, 1)
    sd = np.sqrt(var)
    out = np.where(sd > 0, (a - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    return _out(np.where(valid, out, np.nan), squeeze)


class PercentileNormalizer:
    """x -> mid-distribution function of a reference sample of the same model's scores."""

    def __init__(self, max_reference: int = 100_000, seed: int = 0) -> None:
        self.max_reference, self.seed = max_reference, seed

    def fit(self, reference: np.ndarray) -> PercentileNormalizer:
        ref = np.asarray(reference, dtype=np.float64).ravel()
        ref = ref[np.isfinite(ref)]
        if ref.size == 0:
            raise ValueError("percentile normalisation needs at least one finite reference score")
        if ref.size > self.max_reference:  # a uniform subsample keeps F unbiased
            ref = np.random.default_rng(self.seed).choice(ref, self.max_reference, replace=False)
        self.reference_ = np.sort(ref)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not hasattr(self, "reference_"):
            raise RuntimeError("PercentileNormalizer is not fitted")
        a = np.asarray(scores, dtype=np.float64)
        _check_values(a)
        ref = self.reference_
        below = np.searchsorted(ref, a, side="left")
        upto = np.searchsorted(ref, a, side="right")
        out = (below + 0.5 * (upto - below)) / ref.size
        return np.where(np.isnan(a), np.nan, out)


def normalize(
    scores: np.ndarray,
    method: Method = "minmax",
    *,
    reference: PercentileNormalizer | None = None,
) -> np.ndarray:
    """Normalise each row (or a 1-D array) with `method`; NaN stays NaN."""
    if method == "minmax":
        return minmax(scores)
    if method == "rank":
        return rank_normalize(scores)
    if method == "zscore":
        return zscore(scores)
    if method == "percentile":
        if reference is None:
            raise ValueError("percentile normalisation needs a fitted reference")
        return reference.transform(scores)
    if method == "none":
        a = np.array(scores, dtype=np.float64, copy=True)
        _check_values(a)
        return a
    raise ValueError(f"unknown normalisation {method!r}")
