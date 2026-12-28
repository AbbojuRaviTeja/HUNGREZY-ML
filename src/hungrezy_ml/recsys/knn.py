"""Neighbourhood collaborative filtering: user-based and item-based KNN.

Notation: R (U x I) sparse, r_ui observed rating or interaction strength, I_u = items of
u, U_i = users of i, mean_u = mean rating of u, N_k(x) = the k most similar rows to x.
A zero in R means "not observed", never "disliked": every sum below runs over observed
entries only.

Storage. R is CSR (compressed sparse row: indptr, indices, data): row slices R_u are
O(nnz of the row), which is what scoring a user needs. CSC is the same for columns
(R_i, the users of an item). Item-based KNN therefore works on R^T in CSR, which is R in
CSC. Memory is about 8 bytes per stored entry (float32 value + int32 column index) plus
the row-pointer array, instead of 4 * U * I bytes dense: Yelp's density is far below 1 %.

Similarity (the `similarity` option, explicit feedback)
    cosine     sim(a, b) = a . b / (||a|| ||b||)   on raw ratings. Every observed rating is
               positive, so this measures overlap more than agreement.
    centered   cosine of mean-centred vectors, z_ui = r_ui - mean_u (default). For items
               this is the adjusted cosine of Sarwar et al. 2001: it removes the
               "generous rater" effect.
    pearson    Pearson correlation over CO-RATED entries only:
               sim(u, v) = sum_{i in I_u & I_v} z_ui z_vi
                           / sqrt(sum_{i in I_u & I_v} z_ui^2 * sum_{i in I_u & I_v} z_vi^2)
               The numerator equals the centred one; the norms shrink to the overlap. It
               uses each user's overall mean (Herlocker et al. 1999), not the mean over the
               overlap, which keeps it computable with three sparse products:
               Z Z^T, (Z o Z) B^T and B (Z o Z)^T (B = 0/1 pattern of R, o = elementwise).
Implicit feedback uses cosine on the confidence vectors (see below); centring makes no
sense when every observed value says "interacted".

Significance shrinkage (Koren 2008): a similarity resting on two co-raters is noise, so
    s'_ab = n_ab / (n_ab + lambda) * s_ab,   n_ab = number of co-raters / co-rated items.

Predictions (explicit ratings)
  user-based   rhat_ui = mean_u + sum_{v in N_k(u) & U_i} s_uv (r_vi - mean_v)
                                  / sum_{v in N_k(u) & U_i} |s_uv|
  item-based   "weighted_average"  rhat_ui = sum_{j in N_k(i) & I_u} s_ij r_uj
                                             / sum_{j in N_k(i) & I_u} |s_ij|
               "mean_centered"     rhat_ui = mean_u + the same sum over z_uj    (default)
  With positive-only neighbourhoods (the default: negative similarities are not stored),
  sum |s| = sum s, so mean_u + sum s (r - mean_u) / sum |s| = sum s r / sum |s|: the two
  item formulas give identical predictions. They differ only if negative neighbours are
  kept, where the centred form is the one that stays on the rating scale.
  Only neighbours who actually rated the item (or items the user actually rated) enter
  the sums. With none (zero similarity mass), the prediction falls back to a baseline:
  the user's mean, else the item's mean, else the global mean. Unknown users and
  restaurants (index -1, as IdEncoder gives) get the same fallbacks.

Ranking score (top-N, Deshpande & Karypis 2004):
    item-based  score_ui = sum_{j in I_u} s_ji z_uj  (j's neighbour lists; not normalised:
                an item supported by many of the user's items should outrank one supported
                by one coincidental neighbour)
    user-based  score_ui = sum_{v in N_k(u)} s_uv z_vi

Implicit feedback (implicit=True): p_ui = 1 if observed else 0, confidence
    c_ui = 1 + alpha * r_ui   on observed entries (alpha = 0: plain 0/1 interactions).
The user vectors are c_u o p_u, so a place visited ten times counts more, both in the
similarities and in the scores. The scores rank items; they are not ratings.

Cost: neighbour search is O(n^2 d) in the worst case; it runs in row blocks keeping the
top k per row, so memory is O(block * n + n * k), never a dense n x n matrix. The stored
similarity matrix holds at most n * k entries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, user_means
from hungrezy_ml.recsys.tfidf import l2_normalize_rows

Similarity = Literal["cosine", "centered", "pearson"]
ItemPrediction = Literal["mean_centered", "weighted_average"]
RATING_MIN, RATING_MAX = 1.0, 5.0


def centred_matrix(train: sp.csr_matrix, means: np.ndarray) -> sp.csr_matrix:
    """z_ui = r_ui - mean_u on observed entries only. Unobserved entries stay 0 (unknown)."""
    z = train.astype(np.float64).tocsr(copy=True)
    z.data -= np.repeat(means, np.diff(z.indptr))
    return z


def confidence_matrix(train: sp.csr_matrix, alpha: float) -> sp.csr_matrix:
    """c_ui = 1 + alpha * r_ui on observed entries; unobserved entries stay 0 (p_ui = 0)."""
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    c = train.astype(np.float64).tocsr(copy=True)
    c.data = 1.0 + alpha * c.data
    return c


def _pattern(x: sp.csr_matrix) -> sp.csr_matrix:
    b = x.copy()
    b.data = np.ones_like(b.data)
    return b


def topk_cosine_neighbors(
    x: sp.csr_matrix,
    k: int,
    *,
    shrinkage: float = 0.0,
    block_size: int = 256,
    min_similarity: float = 0.0,
    corated: bool = False,
    support: sp.csr_matrix | None = None,
) -> sp.csr_matrix:
    """Sparse (n x n) float32 matrix keeping each row's k most similar other rows of x.

    corated=False: cosine over full vectors. corated=True: the norms are taken over the
    entries both rows observed (Pearson-style, see the module docstring). `support` is the
    0/1 pattern of observed entries; by default the non-zeros of x. Pass it when observed
    values can be 0 (a centred rating equal to the user's mean is still observed).
    Self-similarity is removed. Only similarities > min_similarity are kept: negative
    neighbours are dropped by default, which is standard practice for top-N ranking.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    x = sp.csr_matrix(x, dtype=np.float64)
    n = x.shape[0]
    b = (support if support is not None else (x != 0)).astype(np.float32).tocsr()
    if corated:
        sq = x.multiply(x).tocsr().astype(np.float32)
        xs = x.astype(np.float32)
    else:
        xs = l2_normalize_rows(x).astype(np.float32)
    rows, cols, vals = [], [], []
    kk = min(k, n - 1)
    for start in range(0, n, block_size):
        if kk <= 0:
            break
        stop = min(start + block_size, n)
        sims = np.asarray((xs[start:stop] @ xs.T).todense(), dtype=np.float64)
        if corated:
            left = np.asarray((sq[start:stop] @ b.T).todense(), dtype=np.float64)
            right = np.asarray((b[start:stop] @ sq.T).todense(), dtype=np.float64)
            denom = np.sqrt(left * right)
            sims = np.divide(sims, denom, out=np.zeros_like(sims), where=denom > 0)
        if shrinkage > 0:
            co = np.asarray((b[start:stop] @ b.T).todense(), dtype=np.float64)
            sims *= co / (co + shrinkage)
        sims[np.arange(stop - start), np.arange(start, stop)] = 0.0  # no self-neighbour
        idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
        top = np.take_along_axis(sims, idx, axis=1)
        keep = top > min_similarity
        r = np.repeat(np.arange(start, stop), kk).reshape(-1, kk)
        rows.append(r[keep])
        cols.append(idx[keep])
        vals.append(top[keep])
    if not rows:
        return sp.csr_matrix((n, n), dtype=np.float32)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float32,
    )


def save_similarity(sim: sp.csr_matrix, path: Path) -> None:
    """Store a neighbour matrix compressed (scipy .npz); load it with load_similarity."""
    sp.save_npz(Path(path), sim.tocsr(), compressed=True)


def load_similarity(path: Path) -> sp.csr_matrix:
    return sp.load_npz(Path(path)).tocsr()


class _KNNBase(Recommender):
    def __init__(
        self,
        k: int = 50,
        *,
        shrinkage: float = 10.0,
        implicit: bool = False,
        alpha: float = 0.0,
        similarity: Similarity | None = None,
        block_size: int = 256,
    ) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if shrinkage < 0:
            raise ValueError("shrinkage must be >= 0")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if similarity is None:
            similarity = "cosine" if implicit else "centered"
        if similarity not in ("cosine", "centered", "pearson"):
            raise ValueError(f"unknown similarity {similarity!r}")
        if implicit and similarity != "cosine":
            raise ValueError("implicit feedback supports cosine similarity only")
        if not implicit and alpha:
            raise ValueError("alpha (confidence) only applies to implicit feedback")
        self.k, self.shrinkage, self.implicit = k, shrinkage, implicit
        self.alpha, self.similarity, self.block_size = alpha, similarity, block_size

    def _prepare(self, train: sp.csr_matrix) -> None:
        """Set train_, the scoring signal z_ and the vectors used for similarity."""
        self.train_ = sp.csr_matrix(train, copy=True)
        self.train_.sum_duplicates()
        self.pattern_ = _pattern(self.train_)
        self.user_means_ = user_means(self.train_)
        counts = np.diff(self.train_.tocsc().indptr)
        sums = np.asarray(self.train_.sum(axis=0)).ravel()
        self.global_mean_ = float(self.train_.data.mean()) if self.train_.nnz else 0.0
        self.item_means_ = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        if self.implicit:
            self.z_ = confidence_matrix(self.train_, self.alpha)
            self._sim_input = self.z_
        else:
            self.z_ = centred_matrix(self.train_, self.user_means_)
            self._sim_input = self.train_ if self.similarity == "cosine" else self.z_

    def _neighbors(self, x: sp.csr_matrix, pattern: sp.csr_matrix) -> sp.csr_matrix:
        return topk_cosine_neighbors(
            x,
            self.k,
            shrinkage=self.shrinkage,
            block_size=self.block_size,
            corated=self.similarity == "pearson",
            support=pattern,
        )

    @property
    def similarity_nbytes(self) -> int:
        """Memory held by the stored neighbour matrix (values, indices and row pointers)."""
        self._check_fitted()
        s = self.sim_
        return int(s.data.nbytes + s.indices.nbytes + s.indptr.nbytes)

    # -------------------------------------------------------------- rating prediction

    def _baseline(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Fallback when no neighbour evidence exists: user mean, item mean, global mean."""
        n_u, n_i = self.train_.shape
        known_u = (users >= 0) & (users < n_u)
        known_i = (items >= 0) & (items < n_i)
        user_rated = np.zeros(len(users), dtype=bool)
        user_rated[known_u] = np.diff(self.train_.indptr)[users[known_u]] > 0
        out = np.full(len(users), self.global_mean_)
        item_mean = np.full(len(users), np.nan)
        item_mean[known_i] = self.item_means_[items[known_i]]
        has_item = ~np.isnan(item_mean)
        out[has_item] = item_mean[has_item]
        out[user_rated] = self.user_means_[users[user_rated]]
        return out

    def _neighbour_sums(
        self, users: np.ndarray, items: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(sum s * z, sum s * r, sum |s|) over the neighbours that count, per pair."""
        raise NotImplementedError

    def _combine(self, users, centred, raw, mass) -> np.ndarray:
        return self.user_means_[users] + centred / mass

    def predict_many(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Batch rating prediction for (user, item) pairs; -1 marks an unknown ID.

        Vectorised with sparse element-wise products: no Python loop over pairs.
        """
        self._check_fitted()
        if self.implicit:
            raise ValueError("implicit models rank with score(); they do not predict ratings")
        users = np.asarray(users, dtype=np.int64).ravel()
        items = np.asarray(items, dtype=np.int64).ravel()
        if users.shape != items.shape:
            raise ValueError("users and items must have the same length")
        n_u, n_i = self.train_.shape
        if ((users >= n_u) | (items >= n_i) | (users < -1) | (items < -1)).any():
            raise IndexError("index out of range; use -1 for unknown users or items")
        pred = self._baseline(users, items)
        known = (users >= 0) & (items >= 0)
        if known.any():
            ku, ki = users[known], items[known]
            centred, raw, mass = self._neighbour_sums(ku, ki)
            ok = mass > 0  # zero similarity mass: keep the baseline
            sub = pred[known]
            sub[ok] = self._combine(ku[ok], centred[ok], raw[ok], mass[ok])
            pred[known] = sub
        return np.clip(pred, RATING_MIN, RATING_MAX)

    def predict(self, user: int, item: int) -> float:
        return float(self.predict_many(np.array([user]), np.array([item]))[0])


class ItemKNNRecommender(_KNNBase):
    name = "item-knn"

    def __init__(self, k: int = 50, *, prediction: ItemPrediction = "mean_centered", **kw):
        super().__init__(k, **kw)
        if prediction not in ("mean_centered", "weighted_average"):
            raise ValueError(f"unknown prediction {prediction!r}")
        self.prediction = prediction

    def fit(self, train: sp.csr_matrix) -> ItemKNNRecommender:
        self._prepare(train)
        # Item vectors are the columns (CSC view); neighbours are taken over rows of R^T.
        self.sim_ = self._neighbors(self._sim_input.T.tocsr(), self.pattern_.T.tocsr())
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        # score_ui = sum_j z_uj * s_ji (row j of sim_ holds j's neighbours i)
        return np.asarray((self.z_[users] @ self.sim_).todense(), dtype=np.float64)

    def _neighbour_sums(self, users, items):
        # Sums in float64 (stored similarities and ratings are float32).
        s = self.sim_[items].astype(np.float64)  # row p: neighbours j of item i_p, N_k(i_p)
        z, b = self.z_[users], self.pattern_[users].astype(np.float64)
        r = self.train_[users].astype(np.float64)
        centred = np.asarray(s.multiply(z).sum(axis=1)).ravel()
        raw = np.asarray(s.multiply(r).sum(axis=1)).ravel()
        mass = np.asarray(abs(s).multiply(b).sum(axis=1)).ravel()  # only j in I_u
        return centred, raw, mass

    def _combine(self, users, centred, raw, mass) -> np.ndarray:
        if self.prediction == "weighted_average":
            return raw / mass
        return self.user_means_[users] + centred / mass


class UserKNNRecommender(_KNNBase):
    name = "user-knn"

    def fit(self, train: sp.csr_matrix) -> UserKNNRecommender:
        self._prepare(train)
        self.sim_ = self._neighbors(self._sim_input, self.pattern_)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        return np.asarray((self.sim_[users] @ self.z_).todense(), dtype=np.float64)

    def _neighbour_sums(self, users, items):
        s = self.sim_[users].astype(np.float64)  # row p: neighbours v of user u_p, N_k(u_p)
        zt = self.z_.T.tocsr()[items]  # row p: column i_p of z, over all users
        bt = self.pattern_.T.tocsr()[items].astype(np.float64)
        centred = np.asarray(s.multiply(zt).sum(axis=1)).ravel()
        mass = np.asarray(abs(s).multiply(bt).sum(axis=1)).ravel()  # only v in U_i
        return centred, np.zeros_like(centred), mass


KNNKind = Literal["item", "user"]
