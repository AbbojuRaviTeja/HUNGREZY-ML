"""Matrix factorisation: PureSVD, biased MF (FunkSVD), implicit ALS and BPR.

All models learn user factors P (U x f) and item factors Q (I x f), and score s_ui = p_u . q_i.
These factors are the user and restaurant *embeddings*: nearby vectors mean similar taste.

------------------------------------------------------------------------------------------
PureSVD (Cremonesi et al. 2010), for top-N ranking
    R ~ U_f S_f V_f^T (truncated SVD, missing entries treated as 0 *only for ranking*).
    Fold-in scoring: s_u = r_u V_f V_f^T, i.e. project the user's row onto the item space.
    Our randomised SVD (Halko, Martinsson, Tropp 2011):
      1. Omega ~ N(0,1) of shape I x (f+p);  Y = R Omega  (sample the range of R)
      2. q power iterations Y = R (R^T Y), re-orthonormalised (sharpen the spectrum)
      3. Q = orth(Y);  B = Q^T R  (small (f+p) x I);  SVD of B = U_b S V^T;  U = Q U_b
    Cost O(nnz * (f+p) * q) instead of O(U * I * min(U, I)) for a dense SVD.
    Input: give PureSVD positive feedback (rating >= 4 -> 1). On raw ratings a 1-star
    review still adds "mass" to an item and pulls it into the user's recommendations.
    Convergence slows when neighbouring singular values are close; raise n_iter then.

------------------------------------------------------------------------------------------
Biased MF / FunkSVD (Koren, Bell, Volinsky 2009), explicit ratings
    rhat_ui = mu + b_u + b_i + p_u . q_i
    min  sum_{(u,i) observed} (r_ui - rhat_ui)^2 + lambda (b_u^2 + b_i^2 + |p_u|^2 + |q_i|^2)
    Only OBSERVED ratings enter the loss: a missing rating is unknown, not 0.
    Weak at top-N ranking: it never sees which places users did NOT choose. Use it
    for rating prediction, or as one feature in the hybrid/LTR model.
    Mini-batch SGD with e = r - rhat:   p_u += lr (e q_i - lambda p_u),  and similarly for the rest.

------------------------------------------------------------------------------------------
Implicit ALS (Hu, Koren, Volinsky 2008)
    preference p_ui = 1 if r_ui > 0 else 0;  confidence c_ui = 1 + alpha * r_ui
    min  sum_{u,i} c_ui (p_ui - x_u . y_i)^2 + lambda (sum |x_u|^2 + sum |y_i|^2)
    Unobserved pairs ARE in the loss, but with the lowest confidence (c = 1). That is the
    principled way to use missing data: "probably not interested, weakly held".
    Fixing Y makes the problem a ridge regression per user, solved exactly:
        x_u = (Y^T C_u Y + lambda I)^-1 Y^T C_u p_u
    with Y^T C_u Y = Y^T Y + Y^T (C_u - I) Y. Y^T Y is shared and C_u - I is non-zero only on
    the user's items, so each solve costs O(f^2 n_u + f^3). Each half-step minimises the
    loss exactly, so the loss can never go up between iterations; the tests check this.

------------------------------------------------------------------------------------------
BPR (Rendle et al. 2009), pairwise ranking from implicit feedback
    For user u, an observed item i should outrank an unobserved item j:
        x_uij = s_ui - s_uj,   maximise  sum ln sigma(x_uij) - lambda |theta|^2
    This optimises AUC directly. Negatives j are sampled uniformly from items u has NOT
    interacted with (rejection sampling), so a true positive is never used as a negative.
    Gradient step with g = 1 - sigma(x_uij) = sigma(-x_uij):
        p_u += lr (g (q_i - q_j) - lambda p_u)
        q_i += lr (g p_u - lambda q_i),   q_j += lr (-g p_u - lambda q_j)

Limitations shared by all: no signal for users or items absent from training (cold start).
New users can be *folded in* (ALS `fold_in`) from a few interactions without retraining.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, top_k
from hungrezy_ml.utils.reproducibility import make_rng


def randomized_svd(
    a: sp.spmatrix | np.ndarray,
    rank: int,
    *,
    oversample: int = 10,
    n_iter: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated SVD a ~ U diag(s) Vt via randomised range finding. Returns (U, s, Vt)."""
    m, n = a.shape
    if not 0 < rank <= min(m, n):
        raise ValueError("rank must be in 1..min(shape)")
    rng = make_rng(seed)
    ell = min(rank + oversample, min(m, n))
    omega = rng.standard_normal((n, ell))
    y = a @ omega
    q, _ = np.linalg.qr(y)
    for _ in range(n_iter):
        z, _ = np.linalg.qr(a.T @ q)
        q, _ = np.linalg.qr(a @ z)
    b = np.asarray(q.T @ a) if sp.issparse(a) else q.T @ a
    if sp.issparse(b):
        b = b.toarray()
    ub, s, vt = np.linalg.svd(np.asarray(b), full_matrices=False)
    u = q @ ub
    # Sign convention: largest-|value| entry of each left vector positive (deterministic).
    signs = np.sign(u[np.argmax(np.abs(u), axis=0), np.arange(u.shape[1])])
    signs[signs == 0] = 1
    u, vt = u * signs, vt * signs[:, None]
    return u[:, :rank], s[:rank], vt[:rank]


class _FactorModel(Recommender):
    user_factors_: np.ndarray
    item_factors_: np.ndarray

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        return self.user_factors_[users] @ self.item_factors_.T

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Nearest restaurants in embedding space (cosine), excluding the item itself."""
        self._check_fitted()
        q = self.item_factors_
        norms = np.linalg.norm(q, axis=1)
        norms[norms == 0] = 1.0
        sims = (q @ q[item]) / (norms * norms[item])
        excl = sp.csr_matrix(([1.0], ([0], [item])), shape=(1, q.shape[0]))
        return top_k(sims[None, :], k, exclude=excl)


class PureSVDRecommender(_FactorModel):
    name = "pure-svd"

    def __init__(self, factors: int = 50, *, seed: int = 0, n_iter: int = 4) -> None:
        self.factors, self.seed, self.n_iter = factors, seed, n_iter

    def fit(self, train: sp.csr_matrix) -> PureSVDRecommender:
        self.train_ = train.tocsr().astype(np.float64)
        f = min(self.factors, min(train.shape) - 1)
        u, s, vt = randomized_svd(self.train_, f, seed=self.seed, n_iter=self.n_iter)
        self.singular_values_ = s
        self.item_factors_ = vt.T  # V_f
        self.user_factors_ = u * s  # U_f S_f = R V_f  (so s_u = r_u V V^T)
        return self


class BiasedMFRecommender(_FactorModel):
    """Explicit-rating MF trained by mini-batch SGD on observed entries only."""

    name = "biased-mf"

    def __init__(
        self,
        factors: int = 32,
        *,
        epochs: int = 30,
        lr: float = 0.01,
        reg: float = 0.05,
        batch_size: int = 1024,
        seed: int = 0,
    ) -> None:
        self.factors, self.epochs, self.lr, self.reg = factors, epochs, lr, reg
        self.batch_size, self.seed = batch_size, seed

    def fit(self, train: sp.csr_matrix) -> BiasedMFRecommender:
        self.train_ = train.tocsr()
        coo = self.train_.tocoo()
        u_idx, i_idx, r = coo.row, coo.col, coo.data.astype(np.float64)
        rng = make_rng(self.seed)
        n_u, n_i = train.shape
        self.mu_ = float(r.mean()) if r.size else 0.0
        p = rng.normal(0, 0.1, (n_u, self.factors))
        q = rng.normal(0, 0.1, (n_i, self.factors))
        bu, bi = np.zeros(n_u), np.zeros(n_i)
        self.train_rmse_ = []
        for _ in range(self.epochs):
            order = rng.permutation(r.size)
            for s in range(0, r.size, self.batch_size):
                b = order[s : s + self.batch_size]
                u, i = u_idx[b], i_idx[b]
                pred = self.mu_ + bu[u] + bi[i] + np.einsum("ij,ij->i", p[u], q[i])
                e = r[b] - pred
                pu, qi = p[u].copy(), q[i].copy()
                np.add.at(bu, u, self.lr * (e - self.reg * bu[u]))
                np.add.at(bi, i, self.lr * (e - self.reg * bi[i]))
                np.add.at(p, u, self.lr * (e[:, None] * qi - self.reg * pu))
                np.add.at(q, i, self.lr * (e[:, None] * pu - self.reg * qi))
            pred_all = self.mu_ + bu[u_idx] + bi[i_idx] + np.einsum("ij,ij->i", p[u_idx], q[i_idx])
            self.train_rmse_.append(float(np.sqrt(np.mean((r - pred_all) ** 2))))
            if not np.isfinite(self.train_rmse_[-1]):
                raise FloatingPointError("SGD diverged; lower the learning rate")
        self.user_factors_, self.item_factors_ = p, q
        self.user_bias_, self.item_bias_ = bu, bi
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Rating predictions for (user, item) pairs, clipped to the 1..5 scale."""
        self._check_fitted()
        users, items = np.asarray(users), np.asarray(items)
        raw = (
            self.mu_
            + self.user_bias_[users]
            + self.item_bias_[items]
            + np.einsum("ij,ij->i", self.user_factors_[users], self.item_factors_[items])
        )
        return np.clip(raw, 1.0, 5.0)

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        return (
            self.user_factors_[users] @ self.item_factors_.T
            + self.item_bias_[None, :]
            + self.user_bias_[users][:, None]
        )


class ALSRecommender(_FactorModel):
    """Implicit-feedback ALS implemented from scratch (exact per-row ridge solves)."""

    name = "als"

    def __init__(
        self,
        factors: int = 32,
        *,
        iterations: int = 15,
        reg: float = 0.1,
        alpha: float = 10.0,
        seed: int = 0,
    ) -> None:
        if alpha < 0 or reg < 0:
            raise ValueError("alpha and reg must be >= 0")
        self.factors, self.iterations, self.reg, self.alpha, self.seed = (
            factors,
            iterations,
            reg,
            alpha,
            seed,
        )

    def _solve_side(self, r: sp.csr_matrix, fixed: np.ndarray) -> np.ndarray:
        f = fixed.shape[1]
        gram = fixed.T @ fixed
        reg_eye = self.reg * np.eye(f)
        out = np.zeros((r.shape[0], f))
        for row in range(r.shape[0]):
            s, e = r.indptr[row], r.indptr[row + 1]
            if s == e:
                continue  # no interactions: the exact solution is the zero vector
            idx = r.indices[s:e]
            conf = 1.0 + self.alpha * r.data[s:e]
            y = fixed[idx]
            a = gram + (y.T * (conf - 1.0)) @ y + reg_eye
            b = y.T @ conf  # Y^T C_u p_u, where p_u = 1 on the user's items
            out[row] = np.linalg.solve(a, b)
        return out

    def loss(self) -> float:
        """Full objective, computed in O(nnz f + (U + I) f^2) without a dense U x I matrix."""
        x, y, r = self.user_factors_, self.item_factors_, self.train_
        total_sq = float(np.sum((x.T @ x) * (y.T @ y)))  # sum over all pairs of (x_u . y_i)^2
        coo = r.tocoo()
        s = np.einsum("ij,ij->i", x[coo.row], y[coo.col])
        c = 1.0 + self.alpha * coo.data
        obs = float(np.sum(c * (1.0 - s) ** 2 - s**2))
        return total_sq + obs + self.reg * float(np.sum(x**2) + np.sum(y**2))

    def fit(self, train: sp.csr_matrix) -> ALSRecommender:
        self.train_ = train.tocsr().astype(np.float64)
        rng = make_rng(self.seed)
        n_u, n_i = train.shape
        self.user_factors_ = rng.normal(0, 0.01, (n_u, self.factors))
        self.item_factors_ = rng.normal(0, 0.01, (n_i, self.factors))
        rt = self.train_.T.tocsr()
        self.loss_history_ = []
        for _ in range(self.iterations):
            self.user_factors_ = self._solve_side(self.train_, self.item_factors_)
            self.item_factors_ = self._solve_side(rt, self.user_factors_)
            self.loss_history_.append(self.loss())
        # Finish with a user step: each x_u is then the exact ridge solution for the FINAL
        # item factors (the same solve as fold_in). It can only lower the loss, and it makes
        # the per-item score decomposition in recsys/explain.py exact for served scores.
        self.user_factors_ = self._solve_side(self.train_, self.item_factors_)
        self.loss_history_.append(self.loss())
        return self

    def fold_in(self, items: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
        """Factors for a NEW user from a few interactions, without retraining.

        This is one exact ALS user-step against the trained item factors.
        """
        self._check_fitted()
        items = np.asarray(items, dtype=np.int64)
        vals = np.ones(len(items)) if values is None else np.asarray(values, dtype=np.float64)
        row = sp.csr_matrix(
            (vals, (np.zeros(len(items)), items)), shape=(1, self.item_factors_.shape[0])
        )
        return self._solve_side(row, self.item_factors_)[0]


class BPRRecommender(_FactorModel):
    """BPR-MF implemented from scratch with vectorised mini-batch SGD."""

    name = "bpr"

    def __init__(
        self,
        factors: int = 32,
        *,
        epochs: int = 50,
        lr: float = 0.05,
        reg: float = 0.01,
        batch_size: int = 512,
        seed: int = 0,
    ) -> None:
        self.factors, self.epochs, self.lr, self.reg = factors, epochs, lr, reg
        self.batch_size, self.seed = batch_size, seed

    @staticmethod
    def sample_negatives(
        users: np.ndarray,
        positive_keys: np.ndarray,
        n_items: int,
        rng: np.random.Generator,
        max_tries: int = 50,
    ) -> np.ndarray:
        """Uniform j with (u, j) NOT observed. positive_keys = sorted u * n_items + i."""
        j = rng.integers(0, n_items, users.size)
        for _ in range(max_tries):
            keys = users * n_items + j
            pos = np.searchsorted(positive_keys, keys)
            pos = np.minimum(pos, positive_keys.size - 1)
            bad = positive_keys[pos] == keys
            if not bad.any():
                return j
            j[bad] = rng.integers(0, n_items, int(bad.sum()))
        raise RuntimeError("could not sample negatives; some users interacted with every item")

    def fit(self, train: sp.csr_matrix) -> BPRRecommender:
        self.train_ = train.tocsr()
        coo = self.train_.tocoo()
        n_u, n_i = train.shape
        users_pos, items_pos = coo.row.astype(np.int64), coo.col.astype(np.int64)
        keys = np.sort(users_pos * n_i + items_pos)
        rng = make_rng(self.seed)
        p = rng.normal(0, 0.1, (n_u, self.factors))
        q = rng.normal(0, 0.1, (n_i, self.factors))
        bi = np.zeros(n_i)
        self.auc_history_ = []
        for _ in range(self.epochs):
            order = rng.permutation(users_pos.size)
            correct = 0
            for s in range(0, order.size, self.batch_size):
                b = order[s : s + self.batch_size]
                u, i = users_pos[b], items_pos[b]
                j = self.sample_negatives(u, keys, n_i, rng)
                pu, qi, qj = p[u].copy(), q[i].copy(), q[j].copy()
                x = np.einsum("ij,ij->i", pu, qi - qj) + bi[i] - bi[j]
                correct += int((x > 0).sum())
                g = 1.0 / (1.0 + np.exp(np.clip(x, -35, 35)))  # sigma(-x), overflow-safe
                np.add.at(p, u, self.lr * (g[:, None] * (qi - qj) - self.reg * pu))
                np.add.at(q, i, self.lr * (g[:, None] * pu - self.reg * qi))
                np.add.at(q, j, self.lr * (-g[:, None] * pu - self.reg * qj))
                np.add.at(bi, i, self.lr * (g - self.reg * bi[i]))
                np.add.at(bi, j, self.lr * (-g - self.reg * bi[j]))
            self.auc_history_.append(correct / max(order.size, 1))  # sampled training AUC
        self.user_factors_, self.item_factors_, self.item_bias_ = p, q, bi
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return super().score(users) + self.item_bias_[None, :]


class ImplicitLibRecommender(_FactorModel):
    """The optimised `implicit` library (ALS or BPR), for comparison with the scratch versions."""

    def __init__(
        self,
        algorithm: str = "als",
        *,
        factors: int = 32,
        iterations: int = 15,
        reg: float = 0.1,
        alpha: float = 10.0,
        lr: float = 0.05,
        seed: int = 0,
    ) -> None:
        if algorithm not in {"als", "bpr"}:
            raise ValueError("algorithm must be 'als' or 'bpr'")
        self.algorithm, self.factors, self.iterations = algorithm, factors, iterations
        self.reg, self.alpha, self.lr, self.seed = reg, alpha, lr, seed
        self.name = f"implicit-{algorithm}"

    def fit(self, train: sp.csr_matrix) -> ImplicitLibRecommender:
        from implicit.cpu.als import AlternatingLeastSquares
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        self.train_ = train.tocsr()
        ui = self.train_.astype(np.float32)
        if self.algorithm == "als":
            m = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.reg,
                alpha=self.alpha,
                iterations=self.iterations,
                random_state=self.seed,
                num_threads=1,
            )
        else:
            m = BayesianPersonalizedRanking(
                factors=self.factors,
                learning_rate=self.lr,
                regularization=self.reg,
                iterations=self.iterations,
                random_state=self.seed,
                num_threads=1,
            )
        m.fit(ui, show_progress=False)
        self.user_factors_ = np.asarray(m.user_factors, dtype=np.float64)
        self.item_factors_ = np.asarray(m.item_factors, dtype=np.float64)
        return self
