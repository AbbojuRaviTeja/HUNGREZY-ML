"""Shared synthetic data and ranking-invariant checks for recommender tests.

The synthetic world has a known structure, so the tests can check that models recover it:
users 0..9 like items 0..9 ("pizza" cluster) and users 10..19 like items 10..19
("sushi" cluster). Each user has rated 6 items in their own cluster (4-5 stars) and 1 item
in the other cluster (1-2 stars).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

N_USERS, N_ITEMS = 20, 20


def clustered_matrix(seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for u in range(N_USERS):
        own = np.arange(0, 10) if u < 10 else np.arange(10, 20)
        other = np.arange(10, 20) if u < 10 else np.arange(0, 10)
        liked = rng.choice(own, size=6, replace=False)
        disliked = rng.choice(other, size=1)
        for i in liked:
            rows.append(u)
            cols.append(i)
            vals.append(float(rng.integers(4, 6)))
        rows.append(u)
        cols.append(int(disliked[0]))
        vals.append(float(rng.integers(1, 3)))
    return sp.csr_matrix((vals, (rows, cols)), shape=(N_USERS, N_ITEMS), dtype=np.float32)


def cluster_docs() -> list[list[str]]:
    return [
        ["cuisine=pizza", "cuisine=italian", "price=1"] if i < 10
        else ["cuisine=sushi", "cuisine=japanese", "price=3"]
        for i in range(N_ITEMS)
    ]  # fmt: skip


def in_own_cluster(user: int, items: np.ndarray) -> np.ndarray:
    items = items[items >= 0]
    return (items < 10) if user < 10 else (items >= 10)


def assert_valid_recommendations(
    items: np.ndarray,
    scores: np.ndarray,
    *,
    k: int,
    n_items: int,
    seen: sp.csr_matrix | None = None,
    eligible: np.ndarray | None = None,
) -> None:
    assert items.shape == scores.shape
    assert items.shape[1] == k
    for r in range(items.shape[0]):
        valid = items[r] >= 0
        it, sc = items[r][valid], scores[r][valid]
        assert np.all(np.isfinite(sc)), "non-finite score for a returned item"
        assert len(set(it.tolist())) == len(it), "duplicate recommendation"
        assert np.all(it < n_items)
        assert np.all(np.diff(sc) <= 1e-12), "not sorted by descending score"
        # padding only at the end
        assert not np.any(valid[np.argmin(valid) :]) or valid.all()
        if seen is not None:
            assert not set(it.tolist()) & set(seen[r].indices.tolist()), "recommended a seen item"
        if eligible is not None:
            assert np.all(eligible[it]), "recommended an ineligible item"
