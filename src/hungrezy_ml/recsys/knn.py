"""Neighbourhood collaborative filtering: user-based and item-based KNN.

Notation: R (U x I) observed ratings, I_u = items rated by u, U_i = users who rated i,
mean_u = mean rating of u, N_k(i) = the k items most similar to i.

Similarity between two vectors a, b (rows of the centred matrix):
    cos(a, b) = a . b / (||a|| ||b||)
  * Item-based uses *adjusted cosine*: each rating is centred by its user's mean,
    z_ui = r_ui - mean_u, before taking cosines between item columns. This removes
    "generous rater" bias.
  * User-based on z is Pearson-like correlation over observed entries.
  * implicit=True uses the binary matrix (1 = interacted) instead.

Significance shrinkage (Koren 2008): a similarity based on 2 co-raters is noise, so
    s'_ab = n_ab / (n_ab + lambda) * s_ab,   n_ab = number of co-raters / co-rated items.

Prediction (explicit, item-based):
    rhat_ui = mean_u + sum_{j in N_k(i) & I_u} s_ij z_uj / sum_{j in ...} |s_ij|
Ranking score (top-N, Deshpande & Karypis 2004):
    score_ui = sum_{j in I_u} s_ij z_uj     (no normalisation: an item supported by many
    of the user's items should outrank one supported by a single coincidental neighbour)
User-based is the transpose: score_ui = sum_{v in N_k(u)} s_uv z_vi.

Complexity: neighbour search is O(n^2 * d) in the worst case; we compute it in row blocks
and keep top-k per row, so memory is O(block * n + n * k), not O(n^2).
Limitations: no signal for cold users or items; popular items dominate neighbourhoods;
item-based is usually more stable than user-based when I << U (as on Yelp).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, user_means
from hungrezy_ml.recsys.tfidf import l2_normalize_rows


def centred_matrix(train: sp.csr_matrix, means: np.ndarray) -> sp.csr_matrix:
    """z_ui = r_ui - mean_u on observed entries only. Unobserved entries stay 0 (unknown)."""
    z = train.astype(np.float64).tocsr(copy=True)
    z.data -= np.repeat(means, np.diff(z.indptr))
    return z


def topk_cosine_neighbors(
    x: sp.csr_matrix,
    k: int,
    *,
    shrinkage: float = 0.0,
    block_size: int = 256,
    min_similarity: float = 0.0,
) -> sp.csr_matrix:
    """Sparse (n x n) matrix keeping each row's k most similar other rows of x.

    Self-similarity is removed. Only similarities > min_similarity are kept: negative
    neighbours are dropped by default, which is standard practice for top-N ranking.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    x = sp.csr_matrix(x, dtype=np.float64)
    xn = l2_normalize_rows(x).astype(np.float32)
    support = (x != 0).astype(np.float32).tocsr()
    n = x.shape[0]
    rows, cols, vals = [], [], []
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        sims = np.asarray((xn[start:stop] @ xn.T).todense(), dtype=np.float64)
        if shrinkage > 0:
            co = np.asarray((support[start:stop] @ support.T).todense(), dtype=np.float64)
            sims *= co / (co + shrinkage)
        sims[np.arange(stop - start), np.arange(start, stop)] = 0.0  # no self-neighbour
        kk = min(k, n - 1) if n > 1 else 0
        if kk == 0:
            continue
        idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
        top = np.take_along_axis(sims, idx, axis=1)
        keep = top > min_similarity
        r = np.repeat(np.arange(start, stop), kk).reshape(-1, kk)
        rows.append(r[keep])
        cols.append(idx[keep])
        vals.append(top[keep])
    if not rows:
        return sp.csr_matrix((n, n), dtype=np.float64)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )


class _KNNBase(Recommender):
    def __init__(
        self,
        k: int = 50,
        *,
        shrinkage: float = 10.0,
        implicit: bool = False,
        block_size: int = 256,
    ) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if shrinkage < 0:
            raise ValueError("shrinkage must be >= 0")
        self.k, self.shrinkage, self.implicit, self.block_size = k, shrinkage, implicit, block_size

    def _signal(self, train: sp.csr_matrix) -> sp.csr_matrix:
        self.user_means_ = user_means(train)
        if self.implicit:
            b = train.copy().astype(np.float64)
            b.data[:] = 1.0
            return b
        return centred_matrix(train, self.user_means_)


class ItemKNNRecommender(_KNNBase):
    name = "item-knn"

    def fit(self, train: sp.csr_matrix) -> ItemKNNRecommender:
        self.train_ = train.tocsr()
        self.z_ = self._signal(self.train_)
        # Item vectors are the columns of z, so we take neighbours over the rows of z^T.
        self.sim_ = topk_cosine_neighbors(
            self.z_.T.tocsr(), self.k, shrinkage=self.shrinkage, block_size=self.block_size
        )
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        # score_ui = sum_j z_uj * s_ji (row j of sim_ holds j's neighbours i)
        return np.asarray((self.z_[users] @ self.sim_).todense(), dtype=np.float64)

    def predict(self, user: int, item: int) -> float:
        """Explicit rating prediction (item-based formula, clipped to the 1..5 scale)."""
        self._check_fitted()
        mu = self.user_means_[user]
        row = self.z_[user]
        sims = np.asarray(self.sim_[row.indices, item].todense()).ravel()
        denom = np.abs(sims).sum()
        if denom == 0:
            return float(np.clip(mu, 1, 5))
        return float(np.clip(mu + (sims * row.data).sum() / denom, 1, 5))


class UserKNNRecommender(_KNNBase):
    name = "user-knn"

    def fit(self, train: sp.csr_matrix) -> UserKNNRecommender:
        self.train_ = train.tocsr()
        self.z_ = self._signal(self.train_)
        self.sim_ = topk_cosine_neighbors(
            self.z_, self.k, shrinkage=self.shrinkage, block_size=self.block_size
        )
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        return np.asarray((self.sim_[users] @ self.z_).todense(), dtype=np.float64)

    def predict(self, user: int, item: int) -> float:
        self._check_fitted()
        mu = self.user_means_[user]
        nbrs = self.sim_[user]
        col = self.z_[:, item].toarray().ravel()
        rated = col[nbrs.indices] != 0
        if not rated.any():
            return float(np.clip(mu, 1, 5))
        s, z = nbrs.data[rated], col[nbrs.indices][rated]
        return float(np.clip(mu + (s * z).sum() / np.abs(s).sum(), 1, 5))


KNNKind = Literal["item", "user"]
