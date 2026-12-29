import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from hungrezy_ml.recsys.base import positive_feedback
from hungrezy_ml.recsys.mf import (
    ALSRecommender,
    BiasedMFRecommender,
    BPRRecommender,
    ImplicitLibRecommender,
    PureSVDRecommender,
    randomized_svd,
)
from recsys_helpers import N_ITEMS, assert_valid_recommendations, clustered_matrix, in_own_cluster

# ---------------------------------------------------------------- randomized SVD


def test_randomized_svd_matches_scipy():
    rng = np.random.default_rng(0)
    a = sp.random(60, 40, density=0.2, random_state=1, format="csr")
    # sigma_4 and sigma_5 are nearly equal (2.957 vs 2.946), so power iteration needs
    # more passes to separate them; a known property of the method, not a bug.
    u, s, vt = randomized_svd(a, 5, n_iter=15)
    s_ref = np.sort(svds(a, k=5)[1])[::-1]
    np.testing.assert_allclose(s, s_ref, rtol=1e-6)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=1e-8)  # orthonormal
    assert u.shape == (60, 5) and vt.shape == (5, 40)
    del rng


def test_randomized_svd_exact_on_low_rank():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 20))
    u, s, vt = randomized_svd(a, 3)
    np.testing.assert_allclose((u * s) @ vt, a, atol=1e-8)


def test_randomized_svd_bad_rank():
    with pytest.raises(ValueError):
        randomized_svd(np.ones((3, 3)), 4)


# ---------------------------------------------------------------- shared behaviour


def _models():
    return [
        ("pure-svd", PureSVDRecommender(factors=4), True),
        ("biased-mf", BiasedMFRecommender(factors=4, epochs=60, lr=0.02), False),
        ("als", ALSRecommender(factors=4, iterations=10), True),
        ("bpr", BPRRecommender(factors=8, epochs=80, batch_size=32), True),
        ("implicit-als", ImplicitLibRecommender("als", factors=4, iterations=10), True),
    ]


@pytest.mark.parametrize(("name", "model", "implicit"), _models(), ids=[m[0] for m in _models()])
def test_mf_recommendations_valid_and_recover_clusters(name, model, implicit):
    full = clustered_matrix()
    train = positive_feedback(full) if implicit else full
    model.fit(train)
    users = np.arange(full.shape[0])
    items, scores = model.recommend(users, k=3, seen=full)
    assert_valid_recommendations(items, scores, k=3, n_items=N_ITEMS, seen=full[users])
    hits = np.mean([in_own_cluster(u, items[u]).mean() for u in users])
    # Biased MF minimises error on OBSERVED ratings and never sees what users did not
    # choose, so it is weak at top-N ranking (Cremonesi et al. 2010). It is tested on
    # rating accuracy instead (test_biased_mf_learns_low_rank_ratings_better_than_mean).
    # 60 recommendation slots, so one swap moves `hits` by 0.017. Measured over seeds 0-4,
    # every ALS variant (scratch, implicit CG, implicit exact) lands between 0.88 and 0.97;
    # 0.85 is well above chance (0.5) without depending on a lucky seed.
    if name != "biased-mf":
        assert hits >= 0.85, f"{name}: {hits:.2f}"
    assert np.isfinite(model.user_factors_).all() and np.isfinite(model.item_factors_).all()


@pytest.mark.parametrize("cls", [ALSRecommender, BPRRecommender, BiasedMFRecommender])
def test_mf_reproducible_with_seed(cls):
    train = positive_feedback(clustered_matrix())
    a = cls(factors=4, seed=7).fit(train).score(np.arange(5))
    b = cls(factors=4, seed=7).fit(train).score(np.arange(5))
    np.testing.assert_array_equal(a, b)


def test_similar_items_in_embedding_space():
    m = ALSRecommender(factors=4, iterations=10).fit(positive_feedback(clustered_matrix()))
    items, _ = m.similar_items(2, k=5)
    assert 2 not in items[0]
    assert (items[0] < 10).mean() >= 0.8


# ---------------------------------------------------------------- ALS specifics


def test_als_loss_never_increases():
    m = ALSRecommender(factors=4, iterations=12).fit(positive_feedback(clustered_matrix()))
    diffs = np.diff(m.loss_history_)
    assert (diffs <= 1e-8 * np.abs(m.loss_history_[:-1])).all(), m.loss_history_


def test_als_loss_matches_brute_force():
    m = ALSRecommender(factors=3, iterations=2, alpha=5.0, reg=0.3).fit(clustered_matrix())
    x, y, r = m.user_factors_, m.item_factors_, m.train_.toarray()
    p = (r > 0).astype(float)
    c = 1 + 5.0 * r
    brute = np.sum(c * (p - x @ y.T) ** 2) + 0.3 * (np.sum(x**2) + np.sum(y**2))
    assert m.loss() == pytest.approx(brute, rel=1e-9)


def test_als_cold_user_has_zero_factors_and_fold_in_works():
    full = positive_feedback(clustered_matrix()).tolil()
    full[19, :] = 0
    train = full.tocsr()
    train.eliminate_zeros()
    m = ALSRecommender(factors=4, iterations=10).fit(train)
    assert np.all(m.user_factors_[19] == 0)
    assert np.isfinite(m.score([19])).all()
    x_new = m.fold_in(np.array([10, 11, 12]))  # new user who likes sushi-cluster items
    s = x_new @ m.item_factors_.T
    assert s[10:].mean() > s[:10].mean()


def test_als_rejects_negative_params():
    with pytest.raises(ValueError):
        ALSRecommender(alpha=-1)


# ---------------------------------------------------------------- BPR specifics


def test_bpr_negative_sampler_never_returns_positives():
    train = positive_feedback(clustered_matrix())
    coo = train.tocoo()
    keys = np.sort(coo.row.astype(np.int64) * N_ITEMS + coo.col)
    rng = np.random.default_rng(0)
    users = np.repeat(np.arange(20), 200)
    j = BPRRecommender.sample_negatives(users, keys, N_ITEMS, rng)
    dense = train.toarray()
    assert not dense[users, j].any()


def test_bpr_sampler_fails_loudly_when_impossible():
    keys = np.array([0, 1])  # user 0 interacted with both items
    with pytest.raises(RuntimeError):
        BPRRecommender.sample_negatives(
            np.array([0]), keys, 2, np.random.default_rng(0), max_tries=5
        )


def test_bpr_training_auc_improves():
    m = BPRRecommender(factors=8, epochs=60, batch_size=32).fit(
        positive_feedback(clustered_matrix())
    )
    assert m.auc_history_[-1] > m.auc_history_[0]
    assert m.auc_history_[-1] > 0.9


# ---------------------------------------------------------------- Biased MF specifics


def test_biased_mf_learns_low_rank_ratings_better_than_mean():
    rng = np.random.default_rng(3)
    n_u, n_i, f = 60, 40, 3
    true = 3 + rng.normal(0, 0.6, (n_u, f)) @ rng.normal(0, 0.6, (f, n_i))
    mask = rng.random((n_u, n_i)) < 0.5
    rows, cols = np.nonzero(mask)
    test = rng.random(rows.size) < 0.2
    train = sp.csr_matrix(
        (true[rows[~test], cols[~test]], (rows[~test], cols[~test])), shape=(n_u, n_i)
    )
    m = BiasedMFRecommender(factors=3, epochs=200, lr=0.02, reg=0.02, batch_size=64).fit(train)
    pred = m.predict(rows[test], cols[test])
    truth = np.clip(true[rows[test], cols[test]], 1, 5)
    rmse_model = np.sqrt(np.mean((pred - truth) ** 2))
    rmse_mean = np.sqrt(np.mean((m.mu_ - truth) ** 2))
    assert rmse_model < 0.8 * rmse_mean
    assert m.train_rmse_[-1] < m.train_rmse_[0]


def test_biased_mf_divergence_is_detected():
    with pytest.raises(FloatingPointError):
        BiasedMFRecommender(factors=4, epochs=5, lr=50.0).fit(clustered_matrix())


def test_implicit_lib_bad_algorithm():
    with pytest.raises(ValueError):
        ImplicitLibRecommender("svd")
