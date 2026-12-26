"""Common interface and the shared top-K ranking used by every model.

Notation used across `recsys`:
    U, I      number of users, items (restaurants)
    R         sparse U x I matrix; r_ui = rating (explicit) or 1 (implicit); missing = unknown
    u, i, j   user index, item indices
    s_ui      model score for user u, item i (higher = more relevant)

A missing r_ui means "not observed", NOT "disliked". Models must never read a zero in the
sparse matrix as a negative rating. Implicit models handle this with confidence
weighting (ALS) or pairwise sampling (BPR); explicit models only fit observed entries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_matrix(
    df: pd.DataFrame,
    n_users: int,
    n_items: int,
    *,
    value_col: str | None = "rating",
    user_col: str = "user_idx",
    item_col: str = "item_idx",
) -> sp.csr_matrix:
    """Build a U x I CSR matrix. value_col=None gives binary implicit feedback (all ones)."""
    if df[[user_col, item_col]].duplicated().any():
        raise ValueError("duplicate (user, item) pairs; aggregate them first")
    vals = (
        np.ones(len(df), dtype=np.float32)
        if value_col is None
        else df[value_col].to_numpy(dtype=np.float32)
    )
    m = sp.csr_matrix(
        (vals, (df[user_col].to_numpy(), df[item_col].to_numpy())),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    m.sort_indices()
    return m


def top_k(
    scores: np.ndarray,
    k: int,
    *,
    exclude: sp.csr_matrix | None = None,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k items per row of a (B x I) score matrix.

    exclude:  B x I sparse matrix; non-zero entries are never returned (e.g. seen items).
    eligible: boolean mask over the I items (e.g. open restaurants); False is never returned.

    Returns (items, scores), each B x k, sorted by descending score. Rows with fewer than k
    valid items are padded with item -1 and score -inf. Ties break on lower item index, so
    results are deterministic.

    Cost: O(B * I) for argpartition plus O(B * k log k) for the final sort, cheaper than a
    full O(B * I log I) sort when k << I.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    s = np.array(scores, dtype=np.float64, copy=True)
    if s.ndim != 2:
        raise ValueError("scores must be 2-D (batch x items)")
    if np.isnan(s).any() or np.isposinf(s).any():
        raise ValueError("scores contain NaN or +inf")
    if eligible is not None:
        s[:, ~np.asarray(eligible, dtype=bool)] = -np.inf
    if exclude is not None:
        rows, cols = exclude.nonzero()
        s[rows, cols] = -np.inf

    n = s.shape[1]
    k_eff = min(k, n)
    # Stable tie-break: subtract a tiny amount that grows with the item index.
    tie = np.arange(n, dtype=np.float64) * 1e-12
    keyed = s - tie
    part = np.argpartition(-keyed, kth=k_eff - 1, axis=1)[:, :k_eff]
    part_scores = np.take_along_axis(keyed, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    items = np.take_along_axis(part, order, axis=1)
    out_scores = np.take_along_axis(s, items, axis=1)

    invalid = ~np.isfinite(out_scores)
    items = np.where(invalid, -1, items)
    out_scores = np.where(invalid, -np.inf, out_scores)
    if k_eff < k:
        items = np.pad(items, ((0, 0), (0, k - k_eff)), constant_values=-1)
        out_scores = np.pad(out_scores, ((0, 0), (0, k - k_eff)), constant_values=-np.inf)
    return items.astype(np.int64), out_scores


class Recommender(ABC):
    """Fit on a U x I training matrix, then score or recommend for user indices."""

    name: str = "base"
    train_: sp.csr_matrix

    @abstractmethod
    def fit(self, train: sp.csr_matrix) -> Recommender: ...

    @abstractmethod
    def score(self, users: np.ndarray) -> np.ndarray:
        """Dense (len(users) x I) score matrix. Must be finite for every item."""

    def _check_fitted(self) -> None:
        if not hasattr(self, "train_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted")

    def _check_users(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64).ravel()
        if users.size and (users.min() < 0 or users.max() >= self.train_.shape[0]):
            raise IndexError("user index out of range")
        return users

    def recommend(
        self,
        users: np.ndarray,
        k: int = 10,
        *,
        exclude_seen: bool = True,
        eligible: np.ndarray | None = None,
        seen: sp.csr_matrix | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-k for each user.

        seen: full U x I matrix of ALL the user's interactions, used for exclusion. Pass it
        when the model was trained on a filtered matrix (e.g. positives only), so places
        the user already rated badly are not recommended back to them.
        """
        self._check_fitted()
        users = self._check_users(users)
        scores = self.score(users)
        exclude = None
        if exclude_seen:
            exclude = (seen if seen is not None else self.train_)[users]
        return top_k(scores, k, exclude=exclude, eligible=eligible)


def user_means(train: sp.csr_matrix, default: float | None = None) -> np.ndarray:
    """Mean observed rating per user. Users with no ratings get `default` (global mean)."""
    counts = np.diff(train.indptr)
    sums = np.asarray(train.sum(axis=1)).ravel()
    g = default if default is not None else (train.data.mean() if train.nnz else 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), g).astype(np.float64)


def positive_feedback(train: sp.csr_matrix, threshold: float = 4.0) -> sp.csr_matrix:
    """Explicit ratings -> implicit positives: keep r_ui >= threshold as 1, drop the rest.

    Implicit models (binary KNN, ALS, BPR) treat every stored entry as a positive signal,
    so a 1-star review must not be passed to them as if it were a "like".
    """
    m = train.tocsr(copy=True).astype(np.float32)
    m.data = (m.data >= threshold).astype(np.float32)
    m.eliminate_zeros()
    return m
