"""Non-personalised baselines: popularity and Bayesian weighted rating.

Every personalised model must beat these offline, or it is not worth its cost.

Count popularity
    s_i = v_i, the number of users who interacted with i. Same list for every user.
    Strong on accuracy metrics in long-tail data, but zero personalisation and poor coverage.

Mean rating
    s_i = R_i, the item's mean rating. Problem: one 5-star review beats 1,000 reviews
    averaging 4.8. Small samples have high variance.

Bayesian weighted rating (shrinkage towards the global mean)
    Treat the item's true quality as unknown, with a prior centred on the global mean C
    that is worth m "pseudo-ratings". The posterior mean is

        WR_i = v_i / (v_i + m) * R_i  +  m / (v_i + m) * C

    v_i -> 0 gives WR_i -> C (no evidence, trust the prior);
    v_i -> inf gives WR_i -> R_i (lots of evidence, trust the data).
    m is a hyperparameter: a common default is a quantile of the v_i distribution
    (e.g. the median), and it should be tuned on validation data.

Complexity: O(nnz) to fit, O(I) per user to score. Cold start: works for brand-new users
(that is its main use in production, as the fallback for users with no history).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender


def bayesian_weighted_rating(
    sums: np.ndarray, counts: np.ndarray, *, m: float, global_mean: float
) -> np.ndarray:
    if m < 0:
        raise ValueError("m must be >= 0")
    counts = counts.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / np.maximum(counts, 1), global_mean)
    denom = counts + m
    if m == 0:
        return mean
    return (counts / denom) * mean + (m / denom) * global_mean


class PopularityRecommender(Recommender):
    def __init__(
        self,
        method: Literal["count", "mean", "bayesian"] = "count",
        *,
        m: float | None = None,
        m_quantile: float = 0.5,
    ) -> None:
        if method not in {"count", "mean", "bayesian"}:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.m = m
        self.m_quantile = m_quantile
        self.name = f"popularity-{method}"

    def fit(self, train: sp.csr_matrix) -> PopularityRecommender:
        self.train_ = train.tocsr()
        csc = self.train_.tocsc()
        counts = np.diff(csc.indptr).astype(np.float64)
        sums = np.asarray(csc.sum(axis=0)).ravel().astype(np.float64)
        self.global_mean_ = float(train.data.mean()) if train.nnz else 0.0
        self.counts_ = counts
        if self.method == "count":
            self.item_scores_ = counts
        elif self.method == "mean":
            self.item_scores_ = bayesian_weighted_rating(
                sums, counts, m=0, global_mean=self.global_mean_
            )
        else:
            rated = counts[counts > 0]
            self.m_ = (
                self.m
                if self.m is not None
                else (float(np.quantile(rated, self.m_quantile)) if rated.size else 1.0)
            )
            self.item_scores_ = bayesian_weighted_rating(
                sums, counts, m=self.m_, global_mean=self.global_mean_
            )
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = np.asarray(users).ravel()
        return np.broadcast_to(self.item_scores_, (users.size, self.item_scores_.size)).copy()
