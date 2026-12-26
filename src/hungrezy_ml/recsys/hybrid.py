"""Hybrid recommendation: score normalisation, weighted blending, candidate generation.

Why normalise: ALS scores live around [0, 1], KNN sums can be in the tens, popularity counts
in the thousands. Adding raw scores lets the largest-scale model win. Per-user options:
    min-max:  (s - min_u) / (max_u - min_u)            -> [0, 1]
    z-score:  (s - mean_u) / std_u                      -> mean 0, unit spread
    rank:     1 - rank / I  (rank 0 = best)             -> robust to outliers
Weighted hybrid: s_ui = sum_m w_m * norm(s^m)_ui, with weights tuned on validation data.

Switching for cold start: users with no training interactions get the fallback model
(popularity or onboarding preferences) instead of all-zero personalised scores.

Candidate generation (two-stage ranking): each model nominates its top-N items; the union
is re-ranked by the learning-to-rank model (ltr.py). Recall is set by the candidate stage,
precision by the ranker.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, top_k

Normalization = Literal["minmax", "zscore", "rank", "none"]


def normalize_scores(scores: np.ndarray, method: Normalization = "minmax") -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if method == "none":
        return s.copy()
    if method == "minmax":
        lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
        rng = hi - lo
        return np.divide(s - lo, rng, out=np.zeros_like(s), where=rng > 0)
    if method == "zscore":
        mu, sd = s.mean(axis=1, keepdims=True), s.std(axis=1, keepdims=True)
        return np.divide(s - mu, sd, out=np.zeros_like(s), where=sd > 0)
    if method == "rank":
        # Average ranks for ties, so equal scores get equal normalised values.
        from scipy.stats import rankdata

        r = rankdata(-s, axis=1, method="average") - 1
        return 1.0 - r / max(s.shape[1], 1)
    raise ValueError(f"unknown normalization {method!r}")


class WeightedHybrid(Recommender):
    """Blend already-fitted models. `train` is the full interaction matrix (for exclusion)."""

    name = "hybrid"

    def __init__(
        self,
        models: Mapping[str, Recommender],
        weights: Mapping[str, float],
        *,
        normalization: Normalization = "minmax",
        fallback: Recommender | None = None,
    ) -> None:
        if set(models) != set(weights):
            raise ValueError("models and weights must have the same keys")
        if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("weights must be >= 0 and not all zero")
        self.models, self.weights = dict(models), dict(weights)
        self.normalization, self.fallback = normalization, fallback

    def fit(self, train: sp.csr_matrix) -> WeightedHybrid:
        """Models are fitted separately (on explicit or positive data, as each needs)."""
        self.train_ = train.tocsr()
        self.cold_ = np.diff(self.train_.indptr) == 0
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        total = sum(self.weights.values())
        out = np.zeros((users.size, self.train_.shape[1]))
        for name, model in self.models.items():
            w = self.weights[name] / total
            if w:
                out += w * normalize_scores(model.score(users), self.normalization)
        if self.fallback is not None:
            cold = self.cold_[users]
            if cold.any():
                out[cold] = normalize_scores(self.fallback.score(users[cold]), self.normalization)
        return out


def generate_candidates(
    models: Mapping[str, Recommender],
    users: np.ndarray,
    n_per_model: int,
    *,
    seen: sp.csr_matrix,
    eligible: np.ndarray | None = None,
) -> list[np.ndarray]:
    """For each user, the de-duplicated union of each model's top-n unseen, eligible items."""
    users = np.asarray(users)
    pools: list[set[int]] = [set() for _ in users]
    for model in models.values():
        items, _ = top_k(model.score(users), n_per_model, exclude=seen[users], eligible=eligible)
        for r, row in enumerate(items):
            pools[r].update(int(i) for i in row if i >= 0)
    return [np.array(sorted(p), dtype=np.int64) for p in pools]
