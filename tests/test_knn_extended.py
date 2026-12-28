"""Similarity variants, exact prediction formulas, confidence weighting, cold start and
storage for the neighbourhood models (recsys/knn.py)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hungrezy_ml.recsys.base import build_matrix
from hungrezy_ml.recsys.knn import (
    ItemKNNRecommender,
    UserKNNRecommender,
    confidence_matrix,
    load_similarity,
    save_similarity,
    topk_cosine_neighbors,
)
from recsys_helpers import assert_valid_recommendations, clustered_matrix

# A tiny explicit matrix where every number can be checked by hand.
#        i0  i1  i2  i3
R = np.array(
    [
        [5, 4, 0, 1],  # u0
        [4, 5, 2, 0],  # u1
        [1, 0, 5, 4],  # u2
        [0, 1, 4, 5],  # u3
    ],
    dtype=float,
)


def csr(a):
    return sp.csr_matrix(a)


def brute_pearson_corated(a, b, ma, mb):
    co = (a != 0) & (b != 0)
    za, zb = a[co] - ma, b[co] - mb
    den = np.sqrt((za**2).sum() * (zb**2).sum())
    return 0.0 if den == 0 else float((za * zb).sum() / den)


def test_pearson_uses_only_corated_entries():
    m = UserKNNRecommender(k=3, shrinkage=0, similarity="pearson").fit(csr(R))
    means = [R[u][R[u] != 0].mean() for u in range(4)]
    for u in range(4):
        for v in range(4):
            if u == v:
                continue
            expected = brute_pearson_corated(R[u], R[v], means[u], means[v])
            got = m.sim_[u, v]
            if expected > 0:
                assert got == pytest.approx(expected, abs=1e-5)
            else:
                assert got == 0  # non-positive neighbours are not stored


def test_similarity_variants_differ_as_the_math_says():
    sims = {
        s: UserKNNRecommender(k=3, shrinkage=0, similarity=s).fit(csr(R)).sim_.toarray()
        for s in ("cosine", "centered", "pearson")
    }
    # Raw cosine: all ratings are positive, so even opposite tastes look similar.
    assert sims["cosine"][0, 2] > 0
    # Centred and Pearson see u0 and u2 disagree: no positive similarity is kept.
    assert sims["centered"][0, 2] == 0 and sims["pearson"][0, 2] == 0
    # u0 and u1 agree under every measure.
    assert all(sims[s][0, 1] > 0 for s in sims)


def test_item_weighted_average_matches_formula_by_hand():
    m = ItemKNNRecommender(k=3, shrinkage=0, prediction="weighted_average").fit(csr(R))
    s = m.sim_.toarray()
    u, i = 0, 2
    nbrs = [j for j in np.nonzero(s[i])[0] if R[u, j] != 0]
    expected = sum(s[i, j] * R[u, j] for j in nbrs) / sum(abs(s[i, j]) for j in nbrs)
    assert m.predict(u, i) == pytest.approx(np.clip(expected, 1, 5))


def test_user_prediction_matches_formula_by_hand():
    m = UserKNNRecommender(k=3, shrinkage=0, similarity="pearson").fit(csr(R))
    s = m.sim_.toarray()
    means = np.array([R[v][R[v] != 0].mean() for v in range(4)])
    u, i = 3, 0
    nbrs = [v for v in np.nonzero(s[u])[0] if R[v, i] != 0]
    assert nbrs, "the example must have evidence"
    num = sum(s[u, v] * (R[v, i] - means[v]) for v in nbrs)
    expected = means[u] + num / sum(abs(s[u, v]) for v in nbrs)
    assert m.predict(u, i) == pytest.approx(np.clip(expected, 1, 5))


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_batch_prediction_equals_single_predictions(cls):
    train = clustered_matrix()
    m = cls(k=5, shrinkage=2.0).fit(train)
    rng = np.random.default_rng(0)
    users, items = rng.integers(0, 20, 50), rng.integers(0, 20, 50)
    batch = m.predict_many(users, items)
    single = [m.predict(int(u), int(i)) for u, i in zip(users, items, strict=True)]
    np.testing.assert_allclose(batch, single)


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_unknown_users_and_restaurants_fall_back_in_order(cls):
    train = csr(R)
    m = cls(k=3, shrinkage=0).fit(train)
    global_mean = R[R != 0].mean()
    item_mean_1 = R[:, 1][R[:, 1] != 0].mean()
    user_mean_2 = R[2][R[2] != 0].mean()
    p = m.predict_many(np.array([-1, -1, 2]), np.array([1, -1, -1]))
    assert p.tolist() == pytest.approx([item_mean_1, global_mean, user_mean_2])
    with pytest.raises(IndexError):
        m.predict(4, 0)
    with pytest.raises(IndexError):
        m.predict(0, -2)


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_zero_similarity_gives_baseline_not_nan(cls):
    # Two users with no item in common and items with no user in common: all similarities 0.
    train = csr(np.array([[5, 0], [0, 2]], dtype=float))
    m = cls(k=1, shrinkage=0).fit(train)
    assert m.sim_.nnz == 0
    p = m.predict_many(np.array([0, 1]), np.array([1, 0]))
    assert np.isfinite(p).all() and p.tolist() == [5.0, 2.0]  # each user's own mean
    assert np.isfinite(m.score(np.array([0, 1]))).all()


@pytest.mark.parametrize("cls", [ItemKNNRecommender, UserKNNRecommender])
def test_cold_start_user_row_gets_valid_recommendations(cls):
    train = clustered_matrix().tolil()
    train[5, :] = 0  # a user with no history
    train = train.tocsr()
    train.eliminate_zeros()
    m = cls(k=5).fit(train)
    items, scores = m.recommend(np.array([5]), k=5)
    assert_valid_recommendations(items, scores, k=5, n_items=20, seen=train[[5]])
    assert m.predict(5, 0) == pytest.approx(train[:, 0].data.mean())  # item mean


def test_duplicate_interactions_are_rejected_or_summed_never_silently_lost():
    df = pd.DataFrame({"user_idx": [0, 0], "item_idx": [1, 1], "rating": [4, 5]})
    with pytest.raises(ValueError, match="duplicate"):
        build_matrix(df, 1, 2)
    # A matrix that arrives with duplicate COO entries is summed once, consistently.
    dup = sp.csr_matrix((np.array([1.0, 2.0]), (np.array([0, 0]), np.array([1, 1]))), shape=(2, 2))
    m = ItemKNNRecommender(k=1, implicit=True).fit(dup)
    assert m.train_.nnz == 1 and m.train_[0, 1] == 3.0


# ---------------------------------------------------------------- implicit confidence


def test_confidence_matrix_only_touches_observed_entries():
    c = confidence_matrix(csr(np.array([[0, 2.0], [3.0, 0]])), alpha=0.5)
    assert c.toarray().tolist() == [[0, 2.0], [2.5, 0]]
    with pytest.raises(ValueError):
        confidence_matrix(csr(np.eye(2)), alpha=-1)


def test_confidence_changes_which_neighbours_count():
    # u0 visited item 0 ten times and item 1 once. Under alpha = 0 both visits count the
    # same; with confidence, item 0 dominates u0's vector, so a user who loves item 0 is
    # the closer neighbour.
    counts = np.array(
        [
            [10, 1, 0, 0],  # u0
            [10, 0, 1, 0],  # u1: also a heavy item-0 visitor
            [1, 10, 0, 1],  # u2: a heavy item-1 visitor
        ],
        dtype=float,
    )
    flat = UserKNNRecommender(k=2, shrinkage=0, implicit=True, alpha=0).fit(csr(counts))
    conf = UserKNNRecommender(k=2, shrinkage=0, implicit=True, alpha=1).fit(csr(counts))
    f, c = flat.sim_.toarray(), conf.sim_.toarray()
    assert f[0, 1] < f[0, 2]  # binary: u2 shares two items with u0, u1 one
    assert c[0, 1] > c[0, 2]  # confidence: u1 shares u0's heavy item
    # And scores: u0's recommendation for item 2 (u1's) beats item 3 (u2's) only with
    # confidence weighting.
    assert conf.score(np.array([0]))[0, 2] > conf.score(np.array([0]))[0, 3]


def test_invalid_combinations_are_rejected():
    with pytest.raises(ValueError):
        UserKNNRecommender(implicit=True, similarity="pearson")
    with pytest.raises(ValueError):
        ItemKNNRecommender(alpha=2.0)  # confidence without implicit feedback
    with pytest.raises(ValueError):
        ItemKNNRecommender(similarity="jaccard")
    with pytest.raises(ValueError):
        ItemKNNRecommender(prediction="median")
    with pytest.raises(ValueError):
        ItemKNNRecommender(k=5, implicit=True).fit(clustered_matrix()).predict(0, 0)


# ---------------------------------------------------------------- storage and memory


def test_similarity_roundtrip_and_memory_bound(tmp_path):
    train = clustered_matrix()
    m = ItemKNNRecommender(k=3).fit(train)
    assert m.sim_.dtype == np.float32
    assert m.sim_.getnnz(axis=1).max() <= 3  # at most k neighbours per row
    n = train.shape[1]
    assert m.similarity_nbytes <= n * 3 * 8 + (n + 1) * 8  # float32 + int32 per entry
    save_similarity(m.sim_, tmp_path / "sim.npz")
    back = load_similarity(tmp_path / "sim.npz")
    assert (back != m.sim_).nnz == 0


def test_blocked_corated_search_matches_one_block():
    rng = np.random.default_rng(3)
    x = sp.random(40, 15, density=0.3, random_state=4, format="csr")
    x.data = rng.normal(size=x.nnz)
    one = topk_cosine_neighbors(x, k=5, block_size=1000, corated=True).toarray()
    many = topk_cosine_neighbors(x, k=5, block_size=7, corated=True).toarray()
    np.testing.assert_allclose(one, many, atol=1e-6)


def test_item_formulas_coincide_with_positive_only_neighbours():
    # sum |s| == sum s when every stored similarity is positive, so
    # mean_u + sum s (r - mean_u) / sum |s|  ==  sum s r / sum |s|.
    train = clustered_matrix()
    a = ItemKNNRecommender(k=5, prediction="mean_centered").fit(train)
    b = ItemKNNRecommender(k=5, prediction="weighted_average").fit(train)
    assert (a.sim_.data > 0).all()
    users, items = np.repeat(np.arange(20), 20), np.tile(np.arange(20), 20)
    np.testing.assert_allclose(a.predict_many(users, items), b.predict_many(users, items))


def test_cf_study_runs_end_to_end_on_the_synthetic_world():
    from hungrezy_ml.evaluation.cf_study import run_study, synthetic_world

    inter, rest = synthetic_world(n_users=120, n_items=60, visits_per_user=12, seed=1)
    res = run_study(inter, rest, neighbours=10, alphas=(0.0, 2.0), min_user=2, min_item=2)
    board, acc = res["ranking"], res["rating_accuracy"]
    assert "content" in board.index and "item_knn_pearson" in board.index
    assert {"user_knn_implicit_a0", "user_knn_implicit_a2"} <= set(board.index)
    assert board["ndcg@10"].between(0, 1).all()
    assert board.loc["item_knn_cosine", "similarity_bytes"] > 0
    assert {"user_mean", "global_mean", "user_knn_pearson"} <= set(acc.index)
    assert np.isfinite(acc["rmse"]).all() and res["n_warm_test"] > 0
