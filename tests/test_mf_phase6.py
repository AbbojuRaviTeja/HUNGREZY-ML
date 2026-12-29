"""Matrix factorisation: objectives, optimisers, SVD imputation, library equivalence, curves."""

import numpy as np
import pytest
import scipy.sparse as sp

from hungrezy_ml.recsys.base import positive_feedback
from hungrezy_ml.recsys.mf import (
    ALSRecommender,
    BiasedMFRecommender,
    BPRRecommender,
    ImplicitLibRecommender,
    MatrixFactorization,
    PureSVDRecommender,
    SampledAUC,
    SparsePlusLowRank,
    SVDRatingModel,
    als_objective,
    baseline_biases,
    implicit_confidence,
    randomized_svd,
)
from recsys_helpers import clustered_matrix


def low_rank_ratings(n_u=60, n_i=40, f=2, density=0.5, noise=0.0, seed=3):
    """True ratings 3 + P Q^T; a random `density` share observed, split 80/20 train/valid."""
    rng = np.random.default_rng(seed)
    true = 3 + rng.normal(0, 0.7, (n_u, f)) @ rng.normal(0, 0.7, (f, n_i))
    rows, cols = np.nonzero(rng.random((n_u, n_i)) < density)
    vals = true[rows, cols] + rng.normal(0, noise, rows.size)
    held = rng.random(rows.size) < 0.2

    def mat(mask):
        return sp.csr_matrix((vals[mask], (rows[mask], cols[mask])), shape=(n_u, n_i))

    return mat(~held), mat(held), true


def rmse(model, m):
    c = m.tocoo()
    return float(np.sqrt(np.mean((model.predict(c.row, c.col) - c.data) ** 2)))


# ------------------------------------------------------------------ plain / biased MF


@pytest.mark.parametrize("reg_mode", ["frobenius", "weighted"])
@pytest.mark.parametrize("biased", [False, True])
def test_full_batch_epoch_is_exact_gradient_descent(reg_mode, biased):
    """One epoch with batch = all ratings is ONE step  theta -= (lr / 2) dL/dtheta."""
    train, _, _ = low_rank_ratings(n_u=12, n_i=9, density=0.6)
    lr, reg, f, std = 0.01, 0.3, 3, 0.1
    m = MatrixFactorization(
        f,
        epochs=1,
        lr=lr,
        reg=reg,
        batch_size=10**6,
        biased=biased,
        reg_mode=reg_mode,
        init_std=std,
    ).fit(train)
    # Rebuild the initial parameters exactly as fit() draws them.
    rng = np.random.default_rng(0)
    p0 = rng.normal(0, std, (12, f))
    q0 = rng.normal(0, std, (9, f))
    p0[m.n_user_ == 0], q0[m.n_item_ == 0] = 0, 0
    theta0 = [p0, q0, np.zeros(12), np.zeros(9)]

    probe = MatrixFactorization(f, biased=biased, reg_mode=reg_mode, reg=reg)
    probe.train_, probe.n_user_, probe.n_item_ = m.train_, m.n_user_, m.n_item_
    probe.mu_ = m.mu_

    def loss(theta):
        probe.user_factors_, probe.item_factors_, probe.user_bias_, probe.item_bias_ = theta
        return probe.objective()

    learned = [m.user_factors_, m.item_factors_, m.user_bias_, m.item_bias_]
    eps = 1e-6
    for block in range(4 if biased else 2):
        grad = np.zeros_like(theta0[block])
        for idx in np.ndindex(grad.shape):
            up = [t.copy() for t in theta0]
            dn = [t.copy() for t in theta0]
            up[block][idx] += eps
            dn[block][idx] -= eps
            grad[idx] = (loss(up) - loss(dn)) / (2 * eps)
        np.testing.assert_allclose(learned[block], theta0[block] - lr / 2 * grad, atol=1e-8)


def test_frobenius_objective_is_the_stated_loss():
    train, _, _ = low_rank_ratings()
    m = MatrixFactorization(3, epochs=3, reg=0.7).fit(train)
    c = train.tocoo()
    p, q = m.user_factors_, m.item_factors_
    e = c.data - np.einsum("ij,ij->i", p[c.row], q[c.col])
    stated = np.sum(e**2) + 0.7 * (np.sum(p**2) + np.sum(q**2))
    assert m.objective() == pytest.approx(stated, rel=1e-12)
    assert m.history_["train_loss"][-1] == pytest.approx(stated / train.nnz, rel=1e-12)


def test_plain_mf_learns_low_rank_ratings():
    train, valid, _ = low_rank_ratings(noise=0.1)
    # 3 + P Q^T has rank 3: plain p.q has no bias term, so it needs one extra factor for
    # the mean (with f = 2 it cannot represent the data; measured validation RMSE 0.57).
    m = MatrixFactorization(3, epochs=300, lr=0.02, reg=0.5, batch_size=64, patience=0).fit(
        train, valid
    )
    c = valid.tocoo()
    mean_rmse = np.sqrt(np.mean((train.data.mean() - c.data) ** 2))
    assert rmse(m, valid) < 0.5 * mean_rmse
    assert m.history_["train_loss"][-1] < m.history_["train_loss"][0]
    assert len(m.history_["val_rmse"]) == 300


def test_early_stopping_restores_the_best_epoch():
    train, valid, _ = low_rank_ratings(noise=0.4, density=0.3)
    m = MatrixFactorization(10, epochs=400, lr=0.03, reg=0.0, batch_size=32, patience=5).fit(
        train, valid
    )
    v = m.history_["val_rmse"]
    assert m.stopped_early_ and len(v) < 400
    assert m.best_epoch_ == int(np.argmin(v)) + 1
    assert len(v) == m.best_epoch_ + 5  # stopped exactly `patience` epochs after the best
    assert rmse(m, valid) == pytest.approx(min(v), rel=1e-12)  # parameters were restored


def test_min_epochs_holds_off_early_stopping():
    train, valid, _ = low_rank_ratings(noise=0.4, density=0.3)
    m = MatrixFactorization(
        10, epochs=60, lr=0.03, reg=0.0, batch_size=32, patience=1, min_epochs=40
    ).fit(train, valid)
    assert len(m.history_["val_rmse"]) >= 40


def test_no_regularisation_overfits():
    train, valid, _ = low_rank_ratings(noise=0.5, density=0.3)
    kw = {"epochs": 300, "lr": 0.03, "batch_size": 32, "patience": 0}
    free = MatrixFactorization(15, reg=0.0, **kw).fit(train, valid)
    ridge = MatrixFactorization(15, reg=3.0, **kw).fit(train, valid)
    assert free.history_["train_rmse"][-1] < ridge.history_["train_rmse"][-1]
    assert free.history_["val_rmse"][-1] > ridge.history_["val_rmse"][-1]
    # The overfitting signature: validation error rises after its minimum.
    assert free.history_["val_rmse"][-1] > min(free.history_["val_rmse"]) + 0.05


def test_plain_mf_unknown_user_falls_back_to_global_mean():
    train, _, _ = low_rank_ratings()
    lil = train.tolil()
    lil[5, :] = 0
    t = lil.tocsr()
    t.eliminate_zeros()
    m = MatrixFactorization(2, epochs=5).fit(t)
    assert np.all(m.user_factors_[5] == 0)
    assert m.predict([5], [0])[0] == pytest.approx(np.clip(t.data.mean(), 1, 5))


def test_biased_mf_is_weighted_and_biased():
    m = BiasedMFRecommender()
    assert m.biased and m.reg_mode == "weighted" and m.name == "biased-mf"


@pytest.mark.parametrize(
    "kw",
    [{"reg_mode": "l1"}, {"lr": 0}, {"reg": -1}, {"epochs": 0}, {"patience": -1}],
)
def test_mf_rejects_bad_settings(kw):
    with pytest.raises(ValueError):
        MatrixFactorization(**kw)


# ------------------------------------------------------------------ SVD


def test_baseline_biases_match_ridge_least_squares():
    train, _, _ = low_rank_ratings(n_u=15, n_i=10)
    c = train.tocoo()
    mu, bu, bi = baseline_biases(train, reg=2.0, iterations=500)
    # Direct solve of the same ridge problem over [b_u, b_i] with mu fixed at the mean.
    x = np.zeros((train.nnz, 25))
    x[np.arange(train.nnz), c.row] = 1
    x[np.arange(train.nnz), 15 + c.col] = 1
    a = x.T @ x + 2.0 * np.eye(25)
    sol = np.linalg.solve(a, x.T @ (c.data - c.data.mean()))
    assert mu == pytest.approx(c.data.mean())
    np.testing.assert_allclose(np.r_[bu, bi], sol, atol=1e-8)


def test_sparse_plus_low_rank_operator():
    rng = np.random.default_rng(0)
    s = sp.random(30, 20, density=0.2, random_state=1, format="csr")
    a, b = rng.normal(size=(30, 3)), rng.normal(size=(3, 20))
    op = SparsePlusLowRank(s, a, b)
    dense = s.toarray() + a @ b
    m = rng.normal(size=(20, 4))
    np.testing.assert_allclose(op @ m, dense @ m)
    v = rng.normal(size=(30, 2))
    np.testing.assert_allclose(op.T @ v, dense.T @ v)
    u, sv, vt = randomized_svd(op, 4, n_iter=10)
    full = np.linalg.svd(dense, compute_uv=False)
    np.testing.assert_allclose(sv, full[:4], rtol=1e-6)
    # Eckart-Young: the rank-4 truncation's error is exactly the discarded spectrum.
    err = np.linalg.norm(dense - (u * sv) @ vt)
    assert err == pytest.approx(np.sqrt(np.sum(full[4:] ** 2)), rel=1e-6)
    with pytest.raises(ValueError):
        SparsePlusLowRank(s, a, b.T)


def test_svd_rating_model_equals_dense_truncated_svd_of_residuals():
    train, _, _ = low_rank_ratings(n_u=20, n_i=15)
    m = SVDRatingModel(3, n_iter=20).fit(train)
    mu, bu, bi = m.mu_, m.user_bias_, m.item_bias_
    c = train.tocoo()
    z = np.zeros(train.shape)
    z[c.row, c.col] = c.data - (mu + bu[c.row] + bi[c.col])
    u, s, vt = np.linalg.svd(z)
    low = (u[:, :3] * s[:3]) @ vt[:3]
    np.testing.assert_allclose(m.user_factors_ @ m.item_factors_.T, low, atol=1e-8)
    np.testing.assert_allclose(m.singular_values_, s[:3], rtol=1e-8)


def test_hard_impute_beats_baseline_imputation_on_low_rank_data():
    train, valid, _ = low_rank_ratings(n_u=80, n_i=60, density=0.4)
    plain = SVDRatingModel(2).fit(train, valid)
    hard = SVDRatingModel(2, impute_iters=30).fit(train, valid)
    assert rmse(hard, valid) < 0.5 * rmse(plain, valid)
    tr = np.array(hard.history_["train_rmse"])
    assert (np.diff(tr) <= 1e-6).all(), tr  # EM: error on observed entries never goes up
    assert len(hard.history_["val_rmse"]) == 31
    assert hard.name == "svd-hard-impute"


def test_soft_impute_shrinks_singular_values():
    train, _, _ = low_rank_ratings()
    m = SVDRatingModel(3, shrink=1e9).fit(train)
    assert np.all(m.singular_values_ == 0)
    c = train.tocoo()
    baseline = np.clip(m.mu_ + m.user_bias_[c.row] + m.item_bias_[c.col], 1, 5)
    np.testing.assert_allclose(m.predict(c.row, c.col), baseline)
    assert SVDRatingModel(3, impute_iters=2, shrink=0.5).name == "svd-soft-impute"


# ------------------------------------------------------------------ ALS vs implicit


def test_implicit_library_exact_step_equals_scratch_als():
    from implicit.cpu.als import AlternatingLeastSquares

    r = clustered_matrix().astype(np.float64)
    rng = np.random.default_rng(0)
    x0, y0 = rng.normal(0, 0.1, (20, 4)), rng.normal(0, 0.1, (20, 4))
    ours = ALSRecommender(factors=4, reg=0.3, alpha=2.0)
    x1 = ours._solve_side(r, y0)
    y1 = ours._solve_side(r.T.tocsr(), x1)
    lib = AlternatingLeastSquares(
        factors=4,
        regularization=0.3,
        alpha=1.0,
        iterations=1,
        use_cg=False,
        num_threads=1,
        dtype=np.float64,
    )
    lib.user_factors, lib.item_factors = x0.copy(), y0.copy()
    lib.fit(implicit_confidence(r, 2.0), show_progress=False)
    np.testing.assert_allclose(lib.user_factors, x1, atol=1e-10)
    np.testing.assert_allclose(lib.item_factors, y1, atol=1e-10)


def test_implicit_confidence_convention():
    r = sp.csr_matrix(np.array([[0.0, 2.0], [1.0, 0.0]]))
    c = implicit_confidence(r, 5.0)
    np.testing.assert_array_equal(c.toarray(), [[0, 11], [6, 0]])  # 1 + alpha r, zeros stay
    assert r.data.tolist() == [2.0, 1.0]  # input untouched


def test_implicit_lib_als_exact_solver_loss_never_increases():
    train = positive_feedback(clustered_matrix())
    m = ImplicitLibRecommender("als", factors=4, iterations=8, use_cg=False).fit(train)
    h = np.array(m.loss_history_)
    assert len(h) == 8 and (np.diff(h) <= 1e-6 * h[:-1]).all(), h
    assert h[-1] == pytest.approx(
        als_objective(m.user_factors_, m.item_factors_, train.astype(np.float64), 10.0, 0.1),
        rel=1e-5,
    )


def test_implicit_lib_bpr_records_curves():
    full = clustered_matrix()
    train = positive_feedback(full)
    m = ImplicitLibRecommender("bpr", factors=4, iterations=30, lr=0.05).fit(train, train)
    assert len(m.auc_history_) == 30 and len(m.val_auc_history_) == 30
    assert all(0 <= a <= 1 for a in m.auc_history_)
    assert m.item_factors_.shape == (20, 5)  # one extra column: the learned item bias


# ------------------------------------------------------------------ curves and AUC probe


def _split_positives():
    full = positive_feedback(clustered_matrix())
    coo = full.tocoo()
    held = np.random.default_rng(1).random(coo.nnz) < 0.25

    def mat(mask):
        return sp.csr_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=full.shape)

    return mat(~held), mat(held)


def test_sampled_auc_extremes_and_negatives():
    train, valid = _split_positives()
    probe = SampledAUC(valid, train, n_negatives=30)
    known = (train + valid).toarray() > 0
    assert not known[probe.users, probe.neg].any()  # negatives are never known positives
    assert known[probe.users, probe.pos].all()
    truth = valid.toarray()
    assert probe(lambda u, i: truth[u, i]) == 1.0
    assert probe(lambda u, i: -truth[u, i]) == 0.0
    assert probe(lambda u, i: np.zeros(len(u))) == 0.5
    empty = SampledAUC(sp.csr_matrix(train.shape), train)
    assert np.isnan(empty(lambda u, i: np.zeros(len(u))))


def test_als_and_bpr_validation_curves():
    train, valid = _split_positives()
    als = ALSRecommender(factors=4, iterations=6).fit(train, valid)
    # Ceiling here is about 0.85, not 1: a user's unrated places in their OWN cluster are
    # sampled as "negatives" yet deserve the same score as the held-out positive.
    h = als.val_auc_history_
    assert len(h) == 7 and h[-1] > 0.7 and h[-1] > h[0] + 0.2
    bpr = BPRRecommender(factors=8, epochs=200, batch_size=16, patience=5).fit(train, valid)
    v = bpr.val_auc_history_
    assert bpr.best_epoch_ == int(np.argmax(v)) + 1
    assert SampledAUC(valid, train)(bpr.pair_scores) == pytest.approx(max(v))  # restored
    assert bpr.loss_history_[-1] < bpr.loss_history_[0]
    assert max(v) > 0.7


@pytest.mark.parametrize(
    "model",
    [
        MatrixFactorization(3, epochs=3),
        MatrixFactorization(3, epochs=3, biased=True),
        SVDRatingModel(3),
        PureSVDRecommender(3),
        ALSRecommender(3, iterations=2),
        BPRRecommender(3, epochs=2),
    ],
    ids=lambda m: m.name,
)
def test_pair_scores_rank_like_score(model):
    """pair_scores may differ from score only by a per-user constant (same ranking)."""
    full = clustered_matrix()
    model.fit(full if isinstance(model, MatrixFactorization | SVDRatingModel) else (full > 0) * 1.0)
    users = np.repeat(np.arange(20), 20)
    items = np.tile(np.arange(20), 20)
    diff = model.pair_scores(users, items).reshape(20, 20) - model.score(np.arange(20))
    np.testing.assert_allclose(diff - diff[:, :1], 0, atol=1e-9)
