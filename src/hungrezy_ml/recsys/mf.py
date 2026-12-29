"""Matrix factorisation: plain and biased MF, SVD, implicit ALS and BPR.

Every model learns user factors P (U x f) and item factors Q (I x f) and scores
s_ui = p_u . q_i (plus biases where stated). These factor rows are the user and
restaurant *embeddings*: users with similar taste, and restaurants liked by the same
people, end up with nearby vectors. The full derivations are in docs/matrix_factorization.md.

Two families, which must not be mixed up:

  EXPLICIT (ratings, 1-5 stars)  MatrixFactorization, BiasedMFRecommender, SVDRatingModel.
      Fit only OBSERVED ratings and predict a star rating. Measured by RMSE / MAE.
  IMPLICIT (did u engage with i)  PureSVDRecommender, ALSRecommender, BPRRecommender,
      ImplicitLibRecommender. Fit the whole user x item space, where a missing entry is
      "unknown, weakly assumed not preferred", and rank. Measured by NDCG / recall / AUC.

------------------------------------------------------------------------------------------
Plain MF (the objective as stated), explicit ratings
    rhat_ui = p_u . q_i
    L = sum_{(u,i) in Omega} (r_ui - p_u . q_i)^2 + lambda (|P|_F^2 + |Q|_F^2)
    Mini-batch SGD. L is split into one term per observed rating,
        l_ui = e_ui^2 + lambda (|p_u|^2 / n_u + |q_i|^2 / n_i),     e_ui = r_ui - rhat_ui,
    whose sum is exactly L (each user's n_u terms add back one lambda |p_u|^2). The step
    on one term (the factor 2 folded into the learning rate eta):
        p_u += eta (e_ui q_i - lambda p_u / n_u),   q_i += eta (e_ui p_u - lambda q_i / n_i)
    reg_mode="weighted" drops the 1/n division: lambda sum_u n_u |p_u|^2, the
    "weighted-lambda" penalty (Zhou et al. 2008) that taxes heavy users more. It is the
    penalty Funk/Koren-style SGD actually optimises.
    Early stopping: after each epoch, compute validation RMSE on a LATER time slice; keep
    the best epoch's parameters and stop after `patience` epochs without improvement.

Biased MF (Koren, Bell, Volinsky 2009):  rhat_ui = mu + b_u + b_i + p_u . q_i, so the
factors model only the *interaction*, not the fact that some users rate everything high.

------------------------------------------------------------------------------------------
SVD for ratings (SVDRatingModel)
    A rating matrix is mostly MISSING, and SVD needs a complete matrix. Filling the gaps
    with 0 says "every unrated place is a 0-star place", which is wrong. Instead:
      1. baseline b_ui = mu + b_u + b_i (ridge-regularised biases, closed form);
      2. residuals z_ui = r_ui - b_ui on observed entries, 0 elsewhere ("missing = the
         baseline", a neutral guess);
      3. truncated SVD Z ~ U_k S_k V_k^T (Eckart-Young: the best rank-k approximation in
         Frobenius norm of the IMPUTED matrix), and predict b_ui + (U_k S_k V_k^T)_ui.
    The imputed zeros still pull the fit toward the baseline. Hard-impute (an EM
    algorithm) repairs this by refilling the missing cells with the current low-rank
    estimate L and re-running the SVD:
        X = P_Omega(Z) + P_Omega^perp(L) = P_Omega(Z - L) + L      (sparse + low rank)
    Each step can only lower the squared error on observed entries (for an exact SVD).
    Soft-impute (Mazumder, Hastie, Tibshirani 2010) also shrinks singular values,
    s -> max(s - shrink, 0): the nuclear-norm penalty, SVD's answer to regularisation.
    X is never formed: the randomised SVD only needs X @ M and X^T @ M.

PureSVD (Cremonesi et al. 2010), top-N ranking from implicit positives
    R ~ U_f S_f V_f^T with missing = 0, which IS the implicit-feedback assumption; score
    s_u = r_u V_f V_f^T (project the user's row onto the item space).
    Randomised SVD (Halko, Martinsson, Tropp 2011):
      1. Omega ~ N(0,1) of shape I x (f+p);  Y = R Omega  (sample the range of R)
      2. q power iterations Y = R (R^T Y), re-orthonormalised (sharpen the spectrum)
      3. Q = orth(Y);  B = Q^T R  (small (f+p) x I);  SVD of B = U_b S V^T;  U = Q U_b
    Cost O(nnz (f+p) q) instead of O(U I min(U, I)) for a dense SVD. Convergence slows
    when neighbouring singular values are close; raise n_iter then.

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
    The `implicit` library reads the matrix value AS the confidence (c = alpha * value), so
    ImplicitLibRecommender passes 1 + alpha * r with alpha = 1 to optimise this same loss.
    With its exact solver (use_cg=False) one library iteration equals ours to ~1e-15.

------------------------------------------------------------------------------------------
BPR (Rendle et al. 2009), pairwise ranking from implicit feedback
    For user u, an observed item i should outrank an unobserved item j:
        x_uij = s_ui - s_uj,   L_BPR = -sum ln sigma(x_uij) + lambda |theta|^2
    This is a smooth surrogate of AUC. Negatives j are sampled uniformly from items u has
    NOT interacted with (rejection sampling), so a true positive is never used as one.
    Gradient step with g = 1 - sigma(x_uij) = sigma(-x_uij):
        p_u += eta (g (q_i - q_j) - lambda p_u)
        q_i += eta (g p_u - lambda q_i),   q_j += eta (-g p_u - lambda q_j)

Limitations shared by all: no signal for users or items absent from training (cold start).
New users can be *folded in* (ALS `fold_in`) from a few interactions without retraining.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, top_k
from hungrezy_ml.utils.reproducibility import make_rng

# ------------------------------------------------------------------------------ SVD tools


class SparsePlusLowRank:
    """X = S + A @ B (S sparse m x n, A m x k, B k x n), applied without forming X."""

    def __init__(self, s: sp.spmatrix, a: np.ndarray, b: np.ndarray) -> None:
        if a.shape[0] != s.shape[0] or b.shape[1] != s.shape[1] or a.shape[1] != b.shape[0]:
            raise ValueError("shapes do not line up")
        self.s, self.a, self.b = sp.csr_matrix(s), a, b
        self.shape = s.shape

    def __matmul__(self, m: np.ndarray) -> np.ndarray:
        return np.asarray(self.s @ m) + self.a @ (self.b @ m)

    @property
    def T(self) -> SparsePlusLowRank:  # mirrors ndarray.T
        return SparsePlusLowRank(self.s.T.tocsr(), self.b.T, self.a.T)

    def toarray(self) -> np.ndarray:
        return self.s.toarray() + self.a @ self.b


def randomized_svd(
    a: sp.spmatrix | np.ndarray | SparsePlusLowRank,
    rank: int,
    *,
    oversample: int = 10,
    n_iter: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated SVD a ~ U diag(s) Vt via randomised range finding. Returns (U, s, Vt).

    `a` only needs `shape`, `a @ M` and `a.T @ M`, so sparse and implicit operators work.
    """
    m, n = a.shape
    if not 0 < rank <= min(m, n):
        raise ValueError("rank must be in 1..min(shape)")
    rng = make_rng(seed)
    ell = min(rank + oversample, min(m, n))
    omega = rng.standard_normal((n, ell))
    y = np.asarray(a @ omega)
    q, _ = np.linalg.qr(y)
    for _ in range(n_iter):
        z, _ = np.linalg.qr(np.asarray(a.T @ q))
        q, _ = np.linalg.qr(np.asarray(a @ z))
    b = np.asarray(a.T @ q).T  # Q^T A, computed as (A^T Q)^T
    ub, s, vt = np.linalg.svd(b, full_matrices=False)
    u = q @ ub
    # Sign convention: largest-|value| entry of each left vector positive (deterministic).
    signs = np.sign(u[np.argmax(np.abs(u), axis=0), np.arange(u.shape[1])])
    signs[signs == 0] = 1
    u, vt = u * signs, vt * signs[:, None]
    return u[:, :rank], s[:rank], vt[:rank]


def baseline_biases(
    train: sp.csr_matrix, *, reg: float = 10.0, iterations: int = 10
) -> tuple[float, np.ndarray, np.ndarray]:
    """mu, b_u, b_i minimising sum_Omega (r - mu - b_u - b_i)^2 + reg (|b_u|^2 + |b_i|^2).

    Coordinate descent with closed-form steps: b_i = sum_u (r_ui - mu - b_u) / (reg + n_i),
    then b_u likewise. Each step solves its block exactly, so the loss never goes up.
    Rows or columns with no ratings get bias 0 (shrunk all the way to the mean).
    """
    r = train.tocsr().astype(np.float64)
    coo = r.tocoo()
    mu = float(coo.data.mean()) if r.nnz else 0.0
    n_u = np.bincount(coo.row, minlength=r.shape[0]).astype(np.float64)
    n_i = np.bincount(coo.col, minlength=r.shape[1]).astype(np.float64)
    bu, bi = np.zeros(r.shape[0]), np.zeros(r.shape[1])
    for _ in range(iterations):
        bi = np.bincount(coo.col, coo.data - mu - bu[coo.row], minlength=r.shape[1]) / (
            reg + n_i + (reg == 0) * (n_i == 0)
        )
        bu = np.bincount(coo.row, coo.data - mu - bi[coo.col], minlength=r.shape[0]) / (
            reg + n_u + (reg == 0) * (n_u == 0)
        )
    return mu, bu, bi


# ------------------------------------------------------------------- validation probes


def sample_negatives(
    users: np.ndarray,
    positive_keys: np.ndarray,
    n_items: int,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> np.ndarray:
    """Uniform j with (u, j) NOT observed. positive_keys = sorted u * n_items + i."""
    j = rng.integers(0, n_items, users.size)
    if positive_keys.size == 0:
        return j
    for _ in range(max_tries):
        keys = users * n_items + j
        pos = np.searchsorted(positive_keys, keys)
        pos = np.minimum(pos, positive_keys.size - 1)
        bad = positive_keys[pos] == keys
        if not bad.any():
            return j
        j[bad] = rng.integers(0, n_items, int(bad.sum()))
    raise RuntimeError("could not sample negatives; some users interacted with every item")


def _pair_keys(*matrices: sp.spmatrix) -> np.ndarray:
    n_items = matrices[0].shape[1]
    keys = [
        m.tocoo().row.astype(np.int64) * n_items + m.tocoo().col.astype(np.int64) for m in matrices
    ]
    return np.unique(np.concatenate(keys))


class SampledAUC:
    """Validation AUC against a FIXED sample of negatives, so epochs are comparable.

    For every held-out positive (u, i), n items j are drawn uniformly from the items u has
    not touched in train or validation. Then
        AUC = mean over (u, i, j) of 1[s_ui > s_uj] + 0.5 * 1[s_ui = s_uj],
    an unbiased estimate of the full AUC of those pairs. Uniform negatives make this an
    easy metric (most items are obscure); it is for learning curves and early stopping,
    while the final comparison uses full-catalogue NDCG / recall on the test window.
    """

    def __init__(
        self,
        valid: sp.spmatrix,
        train: sp.spmatrix,
        *,
        n_negatives: int = 50,
        seed: int = 0,
    ) -> None:
        if valid.shape != train.shape:
            raise ValueError("valid and train must have the same shape")
        coo = sp.csr_matrix(valid).tocoo()
        keep = coo.data != 0
        self.users = np.repeat(coo.row[keep].astype(np.int64), n_negatives)
        self.pos = np.repeat(coo.col[keep].astype(np.int64), n_negatives)
        rng = make_rng(seed)
        self.neg = sample_negatives(self.users, _pair_keys(train, valid), train.shape[1], rng)
        self.n_pairs = int(keep.sum())

    def __call__(self, pair_scores: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> float:
        if self.n_pairs == 0:
            return float("nan")
        sp_ = pair_scores(self.users, self.pos)
        sn = pair_scores(self.users, self.neg)
        return float(np.mean((sp_ > sn) + 0.5 * (sp_ == sn)))


def _as_probe(valid: sp.spmatrix | SampledAUC | None, train: sp.spmatrix) -> SampledAUC | None:
    if valid is None or isinstance(valid, SampledAUC):
        return valid
    return SampledAUC(valid, train)


# ------------------------------------------------------------------------ base class


class _FactorModel(Recommender):
    user_factors_: np.ndarray
    item_factors_: np.ndarray

    def _item_offset(self) -> np.ndarray | None:
        return getattr(self, "item_bias_", None)

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        s = self.user_factors_[users] @ self.item_factors_.T
        off = self._item_offset()
        return s if off is None else s + off[None, :]

    def pair_scores(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Ranking score for each (user, item) pair; the same order as `score`."""
        users, items = np.asarray(users), np.asarray(items)
        s = np.einsum("ij,ij->i", self.user_factors_[users], self.item_factors_[items])
        off = self._item_offset()
        return s if off is None else s + off[items]

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Nearest restaurants in embedding space (cosine), excluding the item itself."""
        self._check_fitted()
        q = self.item_factors_
        norms = np.linalg.norm(q, axis=1)
        norms[norms == 0] = 1.0
        sims = (q @ q[item]) / (norms * norms[item])
        excl = sp.csr_matrix(([1.0], ([0], [item])), shape=(1, q.shape[0]))
        return top_k(sims[None, :], k, exclude=excl)


# --------------------------------------------------------------- explicit-rating models


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


class MatrixFactorization(_FactorModel):
    """Explicit-rating MF from scratch: mini-batch SGD on OBSERVED ratings only.

    biased=False is the plain model rhat = p_u . q_i; biased=True adds mu + b_u + b_i.
    fit(train, valid) records per-epoch training loss, training RMSE and validation RMSE in
    `history_`, and with `patience` > 0 stops early and restores the best epoch.

    min_epochs: early stopping cannot fire before this epoch. Factors start near 0, a saddle
    point of p . q, so the first epochs can be a plateau (or, with biases, a rise in
    validation error while only the biases learn) before the factors pick up structure.
    Without a warm-up, a small patience stops on that plateau.
    """

    name = "mf"

    def __init__(
        self,
        factors: int = 32,
        *,
        epochs: int = 50,
        lr: float = 0.01,
        reg: float = 0.05,
        batch_size: int = 1024,
        biased: bool = False,
        reg_mode: Literal["frobenius", "weighted"] = "frobenius",
        init_std: float = 0.1,
        patience: int = 5,
        min_epochs: int = 0,
        min_delta: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if reg_mode not in {"frobenius", "weighted"}:
            raise ValueError("reg_mode must be 'frobenius' or 'weighted'")
        if lr <= 0 or reg < 0 or epochs < 1 or factors < 1 or patience < 0 or min_epochs < 0:
            raise ValueError("need lr > 0, reg >= 0, epochs, factors >= 1, patience >= 0")
        self.min_epochs = min_epochs
        self.factors, self.epochs, self.lr, self.reg = factors, epochs, lr, reg
        self.batch_size, self.biased, self.reg_mode = batch_size, biased, reg_mode
        self.init_std, self.patience, self.min_delta, self.seed = (
            init_std,
            patience,
            min_delta,
            seed,
        )
        if biased:
            self.name = "biased-mf"

    # The objective, exactly as optimised (see the module docstring).
    def objective(self) -> float:
        coo = self.train_.tocoo()
        e = coo.data - self._raw(coo.row, coo.col)
        p, q = self.user_factors_, self.item_factors_
        if self.reg_mode == "frobenius":
            pen = np.sum(p**2) + np.sum(q**2)
            if self.biased:
                pen += np.sum(self.user_bias_**2) + np.sum(self.item_bias_**2)
        else:
            nu, ni = self.n_user_, self.n_item_
            pen = nu @ np.sum(p**2, axis=1) + ni @ np.sum(q**2, axis=1)
            if self.biased:
                pen += nu @ self.user_bias_**2 + ni @ self.item_bias_**2
        return float(np.sum(e**2) + self.reg * pen)

    def _raw(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        s = np.einsum("ij,ij->i", self.user_factors_[users], self.item_factors_[items])
        if self.biased:
            s = s + self.mu_ + self.user_bias_[users] + self.item_bias_[items]
        return s

    def fit(self, train: sp.csr_matrix, valid: sp.csr_matrix | None = None) -> MatrixFactorization:
        self.train_ = train.tocsr().astype(np.float64)
        coo = self.train_.tocoo()
        u_idx, i_idx, r = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
        n_u, n_i = train.shape
        self.n_user_ = np.bincount(u_idx, minlength=n_u).astype(np.float64)
        self.n_item_ = np.bincount(i_idx, minlength=n_i).astype(np.float64)
        self.global_mean_ = float(r.mean()) if r.size else 0.0
        self.mu_ = self.global_mean_ if self.biased else 0.0
        rng = make_rng(self.seed)
        p = rng.normal(0, self.init_std, (n_u, self.factors))
        q = rng.normal(0, self.init_std, (n_i, self.factors))
        p[self.n_user_ == 0] = 0.0  # no data: the minimiser of the penalty is 0
        q[self.n_item_ == 0] = 0.0
        bu, bi = np.zeros(n_u), np.zeros(n_i)
        self.user_factors_, self.item_factors_ = p, q
        self.user_bias_, self.item_bias_ = bu, bi
        if self.reg_mode == "frobenius":
            ru = self.reg / np.maximum(self.n_user_, 1)
            ri = self.reg / np.maximum(self.n_item_, 1)
        else:
            ru, ri = np.full(n_u, self.reg), np.full(n_i, self.reg)
        if valid is not None:
            vc = sp.csr_matrix(valid).tocoo()
            v_u, v_i, v_r = vc.row, vc.col, vc.data.astype(np.float64)
        self.history_: dict[str, list[float]] = {"train_loss": [], "train_rmse": []}
        if valid is not None:
            self.history_["val_rmse"] = []
        best, best_state, bad = np.inf, None, 0
        self.best_epoch_, self.stopped_early_ = self.epochs, False
        lr = self.lr
        for epoch in range(self.epochs):
            order = rng.permutation(r.size)
            for s in range(0, r.size, self.batch_size):
                b = order[s : s + self.batch_size]
                u, i = u_idx[b], i_idx[b]
                pu, qi = p[u].copy(), q[i].copy()
                e = r[b] - (np.einsum("ij,ij->i", pu, qi) + self.mu_ + bu[u] + bi[i])
                np.add.at(p, u, lr * (e[:, None] * qi - ru[u][:, None] * pu))
                np.add.at(q, i, lr * (e[:, None] * pu - ri[i][:, None] * qi))
                if self.biased:
                    np.add.at(bu, u, lr * (e - ru[u] * bu[u]))
                    np.add.at(bi, i, lr * (e - ri[i] * bi[i]))
            with np.errstate(over="ignore", invalid="ignore"):
                loss = self.objective()
            if not np.isfinite(loss):
                raise FloatingPointError("SGD diverged; lower the learning rate")
            self.history_["train_loss"].append(loss / max(r.size, 1))
            self.history_["train_rmse"].append(_rmse(r, self._raw(u_idx, i_idx)))
            if valid is None:
                continue
            v = _rmse(v_r, self.predict(v_u, v_i))
            self.history_["val_rmse"].append(v)
            if v < best - self.min_delta:
                best, bad, self.best_epoch_ = v, 0, epoch + 1
                best_state = (p.copy(), q.copy(), bu.copy(), bi.copy())
            else:
                bad += 1
                if self.patience and bad >= self.patience and epoch + 1 >= self.min_epochs:
                    self.stopped_early_ = True
                    break
        if best_state is not None:
            p[:], q[:], bu[:], bi[:] = best_state
        return self

    @property
    def train_rmse_(self) -> list[float]:
        return self.history_["train_rmse"]

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Star-rating predictions for (user, item) pairs, clipped to 1..5.

        A user or item with no training ratings has no learned factors: the plain model
        then falls back to the global mean (the biased model's zero factors already do).
        """
        self._check_fitted()
        users, items = np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)
        raw = self._raw(users, items)
        if not self.biased:
            known = (self.n_user_[users] > 0) & (self.n_item_[items] > 0)
            raw = np.where(known, raw, self.global_mean_)
        return np.clip(raw, 1.0, 5.0)

    def score(self, users: np.ndarray) -> np.ndarray:
        s = super().score(users)
        if self.biased:
            s = s + self.item_bias_[None, :]
        return s

    def _item_offset(self) -> np.ndarray | None:
        return None  # item bias is added in score / pair_scores below when biased

    def pair_scores(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self._raw(np.asarray(users), np.asarray(items))


class BiasedMFRecommender(MatrixFactorization):
    """Biased MF with the weighted-lambda penalty (Funk / Koren SGD)."""

    name = "biased-mf"

    def __init__(
        self,
        factors: int = 32,
        *,
        epochs: int = 30,
        lr: float = 0.01,
        reg: float = 0.05,
        batch_size: int = 1024,
        patience: int = 5,
        seed: int = 0,
    ) -> None:
        super().__init__(
            factors,
            epochs=epochs,
            lr=lr,
            reg=reg,
            batch_size=batch_size,
            biased=True,
            reg_mode="weighted",
            patience=patience,
            seed=seed,
        )


class SVDRatingModel(_FactorModel):
    """Rating prediction = baseline + truncated SVD of the residuals (+ hard/soft-impute).

    impute_iters=0 is the classical baseline-imputed SVD. impute_iters > 0 refills missing
    cells with the current low-rank estimate (EM); shrink > 0 soft-thresholds singular
    values (nuclear-norm regularisation). history_ holds RMSE after each stage.
    """

    name = "svd-rating"

    def __init__(
        self,
        factors: int = 20,
        *,
        baseline_reg: float = 10.0,
        impute_iters: int = 0,
        shrink: float = 0.0,
        n_iter: int = 4,
        seed: int = 0,
    ) -> None:
        if factors < 1 or impute_iters < 0 or shrink < 0 or baseline_reg < 0:
            raise ValueError("need factors >= 1 and non-negative impute_iters, shrink, reg")
        self.factors, self.baseline_reg, self.impute_iters = factors, baseline_reg, impute_iters
        self.shrink, self.n_iter, self.seed = shrink, n_iter, seed
        if impute_iters:
            self.name = "svd-soft-impute" if shrink else "svd-hard-impute"

    def _svd(self, x) -> None:
        u, s, vt = randomized_svd(x, self.k_, n_iter=self.n_iter, seed=self.seed)
        s = np.maximum(s - self.shrink, 0.0)
        root = np.sqrt(s)
        self.singular_values_ = s
        self.user_factors_ = u * root  # U sqrt(S):  user . item = (U S V^T)_ui
        self.item_factors_ = vt.T * root

    def fit(self, train: sp.csr_matrix, valid: sp.csr_matrix | None = None) -> SVDRatingModel:
        self.train_ = train.tocsr().astype(np.float64)
        self.mu_, self.user_bias_, self.item_bias_ = baseline_biases(
            self.train_, reg=self.baseline_reg
        )
        coo = self.train_.tocoo()
        rows, cols = coo.row, coo.col
        resid = coo.data - (self.mu_ + self.user_bias_[rows] + self.item_bias_[cols])
        z = sp.csr_matrix((resid, (rows, cols)), shape=train.shape)
        self.k_ = min(self.factors, min(train.shape) - 1)
        if self.k_ < 1:
            raise ValueError("matrix too small for a rank >= 1 factorisation")
        self.history_: dict[str, list[float]] = {"train_rmse": []}
        if valid is not None:
            vc = sp.csr_matrix(valid).tocoo()
            self.history_["val_rmse"] = []

        def record() -> None:
            self.history_["train_rmse"].append(_rmse(coo.data, self._raw(rows, cols)))
            if valid is not None:
                self.history_["val_rmse"].append(_rmse(vc.data, self.predict(vc.row, vc.col)))

        self._svd(z)
        record()
        for _ in range(self.impute_iters):
            low = np.einsum("ij,ij->i", self.user_factors_[rows], self.item_factors_[cols])
            gap = sp.csr_matrix((resid - low, (rows, cols)), shape=train.shape)
            self._svd(SparsePlusLowRank(gap, self.user_factors_, self.item_factors_.T))
            record()
        return self

    def _raw(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return (
            self.mu_
            + self.user_bias_[users]
            + self.item_bias_[items]
            + np.einsum("ij,ij->i", self.user_factors_[users], self.item_factors_[items])
        )

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.clip(self._raw(np.asarray(users), np.asarray(items)), 1.0, 5.0)

    def score(self, users: np.ndarray) -> np.ndarray:
        return super().score(users)  # item_bias_ is added by _FactorModel

    def pair_scores(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self._raw(np.asarray(users), np.asarray(items))


# ------------------------------------------------------------- implicit-feedback models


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


def als_objective(
    x: np.ndarray, y: np.ndarray, r: sp.csr_matrix, alpha: float, reg: float
) -> float:
    """Implicit-ALS loss in O(nnz f + (U + I) f^2), without a dense U x I matrix.

    sum_{all u,i} c (p - s)^2 = sum_{all} s^2 + sum_{observed} [c (1 - s)^2 - s^2].
    """
    total_sq = float(np.sum((x.T @ x) * (y.T @ y)))  # sum over all pairs of (x_u . y_i)^2
    coo = r.tocoo()
    s = np.einsum("ij,ij->i", x[coo.row], y[coo.col])
    c = 1.0 + alpha * coo.data
    obs = float(np.sum(c * (1.0 - s) ** 2 - s**2))
    return total_sq + obs + reg * float(np.sum(x**2) + np.sum(y**2))


def implicit_confidence(train: sp.spmatrix, alpha: float) -> sp.csr_matrix:
    """The matrix to give the `implicit` library so it uses c_ui = 1 + alpha * r_ui.

    The library treats each stored value v as the confidence itself (Hu et al.'s c_ui), and
    its own `alpha` only multiplies v. Passing v = 1 + alpha * r with the library's
    alpha = 1 gives exactly the objective in this module.
    """
    c = sp.csr_matrix(train, dtype=np.float64, copy=True)
    c.data = 1.0 + alpha * c.data
    return c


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
        return als_objective(
            self.user_factors_, self.item_factors_, self.train_, self.alpha, self.reg
        )

    def fit(
        self, train: sp.csr_matrix, valid: sp.csr_matrix | SampledAUC | None = None
    ) -> ALSRecommender:
        """valid: held-out positives (or a prepared SampledAUC) for `val_auc_history_`."""
        self.train_ = train.tocsr().astype(np.float64)
        probe = _as_probe(valid, self.train_)
        rng = make_rng(self.seed)
        n_u, n_i = train.shape
        self.user_factors_ = rng.normal(0, 0.01, (n_u, self.factors))
        self.item_factors_ = rng.normal(0, 0.01, (n_i, self.factors))
        rt = self.train_.T.tocsr()
        self.loss_history_, self.val_auc_history_ = [], []
        for _ in range(self.iterations):
            self.user_factors_ = self._solve_side(self.train_, self.item_factors_)
            self.item_factors_ = self._solve_side(rt, self.user_factors_)
            self.loss_history_.append(self.loss())
            if probe is not None:
                self.val_auc_history_.append(probe(self.pair_scores))
        # Finish with a user step: each x_u is then the exact ridge solution for the FINAL
        # item factors (the same solve as fold_in). It can only lower the loss, and it makes
        # the per-item score decomposition in recsys/explain.py exact for served scores.
        self.user_factors_ = self._solve_side(self.train_, self.item_factors_)
        self.loss_history_.append(self.loss())
        if probe is not None:
            self.val_auc_history_.append(probe(self.pair_scores))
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
        patience: int = 5,
        seed: int = 0,
    ) -> None:
        self.factors, self.epochs, self.lr, self.reg = factors, epochs, lr, reg
        self.batch_size, self.patience, self.seed = batch_size, patience, seed

    sample_negatives = staticmethod(sample_negatives)

    def fit(
        self, train: sp.csr_matrix, valid: sp.csr_matrix | SampledAUC | None = None
    ) -> BPRRecommender:
        """valid: held-out positives; enables `val_auc_history_` and early stopping."""
        self.train_ = train.tocsr()
        probe = _as_probe(valid, self.train_)
        coo = self.train_.tocoo()
        n_u, n_i = train.shape
        users_pos, items_pos = coo.row.astype(np.int64), coo.col.astype(np.int64)
        keys = np.sort(users_pos * n_i + items_pos)
        rng = make_rng(self.seed)
        p = rng.normal(0, 0.1, (n_u, self.factors))
        q = rng.normal(0, 0.1, (n_i, self.factors))
        bi = np.zeros(n_i)
        self.user_factors_, self.item_factors_, self.item_bias_ = p, q, bi
        self.auc_history_, self.loss_history_, self.val_auc_history_ = [], [], []
        best, best_state, bad = -np.inf, None, 0
        self.best_epoch_, self.stopped_early_ = self.epochs, False
        for epoch in range(self.epochs):
            order = rng.permutation(users_pos.size)
            correct, nll = 0, 0.0
            for s in range(0, order.size, self.batch_size):
                b = order[s : s + self.batch_size]
                u, i = users_pos[b], items_pos[b]
                j = sample_negatives(u, keys, n_i, rng)
                pu, qi, qj = p[u].copy(), q[i].copy(), q[j].copy()
                x = np.einsum("ij,ij->i", pu, qi - qj) + bi[i] - bi[j]
                correct += int((x > 0).sum())
                nll += float(np.sum(np.logaddexp(0.0, -x)))  # -ln sigma(x), stable
                g = 1.0 / (1.0 + np.exp(np.clip(x, -35, 35)))  # sigma(-x), overflow-safe
                np.add.at(p, u, self.lr * (g[:, None] * (qi - qj) - self.reg * pu))
                np.add.at(q, i, self.lr * (g[:, None] * pu - self.reg * qi))
                np.add.at(q, j, self.lr * (-g[:, None] * pu - self.reg * qj))
                np.add.at(bi, i, self.lr * (g - self.reg * bi[i]))
                np.add.at(bi, j, self.lr * (-g - self.reg * bi[j]))
            n = max(order.size, 1)
            self.auc_history_.append(correct / n)  # sampled training AUC
            penalty = self.reg * float(np.sum(p**2) + np.sum(q**2) + np.sum(bi**2))
            self.loss_history_.append(nll / n + penalty / n)  # L_BPR per sampled triple
            if not np.isfinite(self.loss_history_[-1]):
                raise FloatingPointError("BPR diverged; lower the learning rate")
            if probe is None:
                continue
            v = probe(self.pair_scores)
            self.val_auc_history_.append(v)
            if v > best:
                best, bad, self.best_epoch_ = v, 0, epoch + 1
                best_state = (p.copy(), q.copy(), bi.copy())
            else:
                bad += 1
                if self.patience and bad >= self.patience:
                    self.stopped_early_ = True
                    break
        if best_state is not None:
            p[:], q[:], bi[:] = best_state
        return self


class ImplicitLibRecommender(_FactorModel):
    """The optimised `implicit` library (ALS or BPR), for comparison with the scratch versions.

    ALS here optimises the same objective as ALSRecommender (see implicit_confidence).
    use_cg=True is the library's fast conjugate-gradient solver (a few CG steps per row,
    approximate); use_cg=False is the exact Cholesky solve.
    """

    def __init__(
        self,
        algorithm: str = "als",
        *,
        factors: int = 32,
        iterations: int = 15,
        reg: float = 0.1,
        alpha: float = 10.0,
        lr: float = 0.05,
        use_cg: bool = True,
        seed: int = 0,
    ) -> None:
        if algorithm not in {"als", "bpr"}:
            raise ValueError("algorithm must be 'als' or 'bpr'")
        self.algorithm, self.factors, self.iterations = algorithm, factors, iterations
        self.reg, self.alpha, self.lr, self.use_cg, self.seed = reg, alpha, lr, use_cg, seed
        self.name = f"implicit-{algorithm}"

    def fit(
        self, train: sp.csr_matrix, valid: sp.csr_matrix | SampledAUC | None = None
    ) -> ImplicitLibRecommender:
        from implicit.cpu.als import AlternatingLeastSquares
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        self.train_ = train.tocsr()
        probe = _as_probe(valid, self.train_)
        self.loss_history_, self.auc_history_, self.val_auc_history_ = [], [], []
        if self.algorithm == "als":
            m = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.reg,
                alpha=1.0,
                iterations=self.iterations,
                use_cg=self.use_cg,
                random_state=self.seed,
                num_threads=1,
            )
            data = implicit_confidence(self.train_, self.alpha).astype(np.float32)
        else:
            m = BayesianPersonalizedRanking(
                factors=self.factors,
                learning_rate=self.lr,
                regularization=self.reg,
                iterations=self.iterations,
                random_state=self.seed,
                num_threads=1,
            )
            data = self.train_.astype(np.float32)
        r64 = self.train_.astype(np.float64)

        def on_epoch(_epoch: int, _secs: float, *extra: float) -> None:
            self.user_factors_ = np.asarray(m.user_factors, dtype=np.float64)
            self.item_factors_ = np.asarray(m.item_factors, dtype=np.float64)
            if self.algorithm == "als":
                self.loss_history_.append(
                    als_objective(self.user_factors_, self.item_factors_, r64, self.alpha, self.reg)
                )
            elif len(extra) >= 2:  # BPR reports (correct, skipped) pairs for the epoch
                correct, skipped = extra[0], extra[1]
                self.auc_history_.append(float(correct) / max(r64.nnz - skipped, 1))
            if probe is not None:
                self.val_auc_history_.append(probe(self.pair_scores))

        m.fit(data, show_progress=False, callback=on_epoch)
        # BPR's last column is a learned item bias (the user side holds a constant 1).
        self.user_factors_ = np.asarray(m.user_factors, dtype=np.float64)
        self.item_factors_ = np.asarray(m.item_factors, dtype=np.float64)
        return self
