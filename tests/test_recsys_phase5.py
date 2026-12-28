import numpy as np
import pytest
import scipy.sparse as sp

from hungrezy_ml.recsys.base import positive_feedback, user_means
from hungrezy_ml.recsys.knn import (
    ItemKNNRecommender,
    UserKNNRecommender,
    centred_matrix,
    topk_cosine_neighbors,
)
from recsys_helpers import N_ITEMS, assert_valid_recommendations, clustered_matrix, in_own_cluster


def brute_force_cosine(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1
    xn = x / norms
    s = xn @ xn.T
    np.fill_diagonal(s, 0)
    return s


def test_centred_matrix_only_touches_observed():
    m = sp.csr_matrix(np.array([[4.0, 0, 2.0], [0, 0, 0]]))
    z = centred_matrix(m, user_means(m))
    assert z.toarray().tolist() == [[1.0, 0.0, -1.0], [0.0, 0.0, 0.0]]
    assert z.nnz == 2  # unobserved stay implicit zeros, not "-mean"


@pytest.mark.parametrize("block", [1, 3, 100])
def test_topk_neighbors_match_brute_force(block):
    rng = np.random.default_rng(1)
    x = rng.random((12, 8)) * (rng.random((12, 8)) > 0.5)
    sim = topk_cosine_neighbors(sp.csr_matrix(x), k=3, block_size=block).toarray()
    bf = brute_force_cosine(x)
    for r in range(12):
        expected = np.sort(bf[r][bf[r] > 0])[::-1][:3]
        got = np.sort(sim[r][sim[r] > 0])[::-1]
        np.testing.assert_allclose(got, expected, rtol=1e-5)
        assert sim[r, r] == 0


def test_shrinkage_penalises_low_support():
    # rows 0,1 share 1 co-rated column; rows 2,3 share 4 (same cosine = 1.0)
    x = sp.csr_matrix(
        np.array(
            [
                [1, 0, 0, 0, 0],
                [1, 0, 0, 0, 0],
                [0, 1, 1, 1, 1],
                [0, 1, 1, 1, 1],
            ],
            dtype=float,
        )
    )
    sim = topk_cosine_neighbors(x, k=1, shrinkage=4).toarray()
    assert sim[0, 1] == pytest.approx(1 / (1 + 4))
    assert sim[2, 3] == pytest.approx(4 / (4 + 4))


def test_topk_invalid_k():
    with pytest.raises(ValueError):
        topk_cosine_neighbors(sp.csr_matrix(np.eye(3)), k=0)


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
@pytest.mark.parametrize("implicit", [False, True])
def test_knn_recovers_clusters_and_is_valid(cls, implicit):
    train = clustered_matrix()
    if implicit:  # implicit models get positives only (rating >= 4), as in production
        train = positive_feedback(train)
    model = cls(k=5, shrinkage=1.0, implicit=implicit).fit(train)
    users = np.arange(train.shape[0])
    items, scores = model.recommend(users, k=3)
    assert_valid_recommendations(items, scores, k=3, n_items=N_ITEMS, seen=train[users])
    hits = np.mean([in_own_cluster(u, items[u]).mean() for u in users])
    assert hits >= 0.9


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_knn_predictions_in_range(cls):
    train = clustered_matrix()
    model = cls(k=5, shrinkage=0.0).fit(train)
    unseen = [(u, i) for u in range(20) for i in range(20) if train[u, i] == 0]
    preds = model.predict_many(*map(np.array, zip(*unseen, strict=True)))
    assert np.all((preds >= 1) & (preds <= 5))


def test_item_knn_prediction_follows_the_evidence():
    """Evidence from a disliked neighbour pulls a prediction below the user's mean; with no
    evidence at all the prediction is exactly the user's mean (the documented fallback).

    Note the consequence: an item with no evidence can out-predict one with slightly
    negative evidence. That is why ranking uses score(), not predicted ratings.
    """
    train = clustered_matrix()
    model = ItemKNNRecommender(k=5, shrinkage=0.0).fit(train)
    mean0 = train[0].data.mean()
    disliked = [int(i) for i, r in zip(train[0].indices, train[0].data, strict=True) if r <= 2]
    rated = set(train[0].indices.tolist())
    for i in range(20):
        if i in rated:
            continue
        evidence = set(model.sim_[i].indices.tolist()) & rated
        p = model.predict(0, i)
        if not evidence:
            assert p == pytest.approx(mean0)
        elif evidence <= set(disliked):
            assert p < mean0


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_knn_cold_user_gets_finite_zero_scores(cls):
    train = clustered_matrix().tolil()
    train[5, :] = 0
    train = train.tocsr()
    train.eliminate_zeros()
    model = cls(k=5).fit(train)
    s = model.score([5])
    assert np.isfinite(s).all()
    assert np.all(s == 0)


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_knn_is_deterministic(cls):
    a = cls(k=5).fit(clustered_matrix()).score(np.arange(20))
    b = cls(k=5).fit(clustered_matrix()).score(np.arange(20))
    np.testing.assert_array_equal(a, b)


def test_knn_bad_params():
    with pytest.raises(ValueError):
        ItemKNNRecommender(k=0)
    with pytest.raises(ValueError):
        UserKNNRecommender(shrinkage=-1)


def test_positive_feedback_threshold():
    m = sp.csr_matrix(np.array([[5.0, 2.0, 4.0, 0.0]]))
    pos = positive_feedback(m)
    assert pos.toarray().tolist() == [[1.0, 0.0, 1.0, 0.0]]
    assert pos.nnz == 2


def test_seen_override_excludes_badly_rated_items():
    full = clustered_matrix()
    model = ItemKNNRecommender(k=5, implicit=True).fit(positive_feedback(full))
    users = np.arange(full.shape[0])
    items, scores = model.recommend(users, k=5, seen=full)
    assert_valid_recommendations(items, scores, k=5, n_items=N_ITEMS, seen=full[users])
