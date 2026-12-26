import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hungrezy_ml.recsys.base import positive_feedback
from hungrezy_ml.recsys.context import (
    distance_relevance,
    haversine_km,
    jaccard,
    mmr_rerank,
    price_relevance,
)
from hungrezy_ml.recsys.hybrid import WeightedHybrid, generate_candidates, normalize_scores
from hungrezy_ml.recsys.ltr import LambdaRankRanker, LeakageError, build_ltr_frame
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.recsys.popularity import PopularityRecommender
from recsys_helpers import N_ITEMS, assert_valid_recommendations, clustered_matrix, in_own_cluster

# ---------------------------------------------------------------- normalisation


def test_minmax_and_constant_rows():
    s = np.array([[1.0, 3.0, 5.0], [2.0, 2.0, 2.0]])
    n = normalize_scores(s, "minmax")
    assert n[0].tolist() == [0.0, 0.5, 1.0]
    assert n[1].tolist() == [0.0, 0.0, 0.0]  # no division by zero


def test_zscore_and_rank():
    s = np.array([[1.0, 2.0, 3.0]])
    z = normalize_scores(s, "zscore")
    assert z.mean() == pytest.approx(0) and z.std() == pytest.approx(1)
    r = normalize_scores(np.array([[10.0, 30.0, 20.0]]), "rank")
    assert r[0].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3])
    with pytest.raises(ValueError):
        normalize_scores(s, "softmax")


def test_normalization_is_scale_invariant():
    s = np.array([[0.1, 0.5, 0.3]])
    for m in ("minmax", "zscore", "rank"):
        np.testing.assert_allclose(normalize_scores(s, m), normalize_scores(s * 1000 + 7, m))


# ---------------------------------------------------------------- hybrid


@pytest.fixture
def fitted():
    full = clustered_matrix()
    pos = positive_feedback(full)
    return full, {
        "als": ALSRecommender(factors=4, iterations=10).fit(pos),
        "pop": PopularityRecommender("count").fit(pos),
    }


def test_hybrid_valid_and_personalised(fitted):
    full, models = fitted
    h = WeightedHybrid(models, {"als": 0.8, "pop": 0.2}).fit(full)
    users = np.arange(20)
    items, scores = h.recommend(users, k=3)
    assert_valid_recommendations(items, scores, k=3, n_items=N_ITEMS, seen=full[users])
    assert np.mean([in_own_cluster(u, items[u]).mean() for u in users]) >= 0.9


def test_hybrid_weight_one_equals_single_model_ranking(fitted):
    full, models = fitted
    h = WeightedHybrid(models, {"als": 1.0, "pop": 0.0}).fit(full)
    a, _ = h.recommend(np.arange(20), k=5)
    b, _ = models["als"].recommend(np.arange(20), k=5, seen=full)
    np.testing.assert_array_equal(a, b)


def test_hybrid_cold_user_uses_fallback(fitted):
    full, models = fitted
    cold = full.tolil()
    cold[3, :] = 0
    cold = cold.tocsr()
    cold.eliminate_zeros()
    pop = PopularityRecommender("count").fit(positive_feedback(cold))
    h = WeightedHybrid(models, {"als": 1.0, "pop": 0.0}, fallback=pop).fit(cold)
    np.testing.assert_allclose(h.score([3])[0], normalize_scores(pop.score([3]))[0])


def test_hybrid_bad_weights(fitted):
    _, models = fitted
    with pytest.raises(ValueError):
        WeightedHybrid(models, {"als": 1.0})
    with pytest.raises(ValueError):
        WeightedHybrid(models, {"als": -1.0, "pop": 1.0})


def test_candidates_are_unseen_unique_and_eligible(fitted):
    full, models = fitted
    eligible = np.ones(N_ITEMS, dtype=bool)
    eligible[[0, 15]] = False
    cands = generate_candidates(models, np.arange(20), 4, seen=full, eligible=eligible)
    for u, c in enumerate(cands):
        assert len(set(c)) == len(c)
        assert not set(c) & set(full[u].indices)
        assert eligible[c].all()


# ---------------------------------------------------------------- context


def test_haversine_known_distance():
    # Philadelphia City Hall -> Times Square NYC is about 130 km
    d = haversine_km(39.9526, -75.1652, 40.7580, -73.9855)
    assert 125 < d < 135
    assert haversine_km(10, 20, 10, 20) == 0.0
    assert np.isfinite(haversine_km(0, 0, 0, 180))  # antipodal-ish: no NaN from arcsin


def test_distance_and_price_relevance():
    assert distance_relevance(np.array([0.0]))[0] == 1.0
    assert distance_relevance(np.array([10.0]), 5)[0] == pytest.approx(np.exp(-2))
    with pytest.raises(ValueError):
        distance_relevance(np.array([1.0]), 0)
    p = price_relevance(np.array([2.0, 4.0, np.nan]), 2.0)
    assert p.tolist() == [1.0, pytest.approx(1 / 3), 0.5]
    assert price_relevance(np.array([1.0]), None).tolist() == [0.5]


def test_mmr_increases_cuisine_diversity():
    tags = [{"pizza"}, {"pizza"}, {"pizza"}, {"thai"}, {"sushi"}]
    rel = np.array([1.0, 0.99, 0.98, 0.6, 0.5])
    pure = mmr_rerank(np.arange(5), rel, tags, 3, lam=1.0)
    diverse = mmr_rerank(np.arange(5), rel, tags, 3, lam=0.5)
    assert pure.tolist() == [0, 1, 2]
    assert diverse[0] == 0  # the most relevant item still comes first
    assert len({next(iter(tags[i])) for i in diverse}) == 3
    with pytest.raises(ValueError):
        mmr_rerank(np.arange(5), rel, tags, 3, lam=2)


def test_jaccard():
    assert jaccard({"a"}, {"a", "b"}) == 0.5
    assert jaccard(set(), set()) == 0.0


# ---------------------------------------------------------------- learning to rank


def _split_world():
    """Feature period: 4 liked items per user. Label period: 2 more own-cluster items."""
    rng = np.random.default_rng(5)
    feat, lab = [], []
    for u in range(20):
        own = np.arange(0, 10) if u < 10 else np.arange(10, 20)
        pick = rng.choice(own, size=6, replace=False)
        feat += [(u, i) for i in pick[:4]]
        lab += [(u, i) for i in pick[4:]]

    def to_csr(pairs):
        r, c = zip(*pairs, strict=True)
        return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(20, N_ITEMS))

    return to_csr(feat), to_csr(lab)


def test_ltr_refuses_leaky_periods(fitted):
    _, models = fitted
    users = np.arange(2)
    cands = [np.array([1, 2]), np.array([3])]
    labels = sp.csr_matrix((20, N_ITEMS))
    with pytest.raises(LeakageError):
        build_ltr_frame(models, users, cands, labels=labels)
    with pytest.raises(LeakageError):
        build_ltr_frame(
            models,
            users,
            cands,
            labels=labels,
            feature_cutoff=pd.Timestamp("2020-01-01"),
            label_start=pd.Timestamp("2019-01-01"),
        )


def test_ltr_end_to_end_beats_popularity_on_unseen_users():
    feat, lab = _split_world()
    models = {
        "als": ALSRecommender(factors=4, iterations=10).fit(feat),
        "pop": PopularityRecommender("count").fit(feat),
    }
    item_feats = pd.DataFrame({"popularity": np.diff(feat.tocsc().indptr)})
    cutoff = pd.Timestamp("2020-01-01")
    users = np.arange(20)
    cands = generate_candidates(models, users, 8, seen=feat)
    frame = build_ltr_frame(
        models,
        users,
        cands,
        item_features=item_feats,
        labels=lab,
        feature_cutoff=cutoff,
        label_start=cutoff,
    )
    train_users = np.r_[0:5, 10:15]
    test_users = np.r_[5:10, 15:20]
    tr = frame[frame.user_idx.isin(train_users)]
    te = frame[frame.user_idx.isin(test_users)]
    cols = [c for c in frame.columns if c not in {"user_idx", "item_idx", "label"}]
    ranker = LambdaRankRanker(n_estimators=50, min_child_samples=5).fit(tr, cols)

    ranked = ranker.rank(te, k=2)
    ltr_hits = np.mean([lab[u, ranked[u]].toarray().mean() for u in test_users])
    pop_items, _ = models["pop"].recommend(test_users, k=2, seen=feat)
    pop_hits = np.mean([lab[u, pop_items[i]].toarray().mean() for i, u in enumerate(test_users)])
    assert ltr_hits > pop_hits
    imp = ranker.feature_importance()
    assert set(imp.index) == set(cols)


def test_ranker_requires_sorted_groups_and_labels():
    df = pd.DataFrame({"user_idx": [1, 0], "item_idx": [0, 1], "f": [0.1, 0.2], "label": [1, 0]})
    with pytest.raises(ValueError, match="sorted"):
        LambdaRankRanker().fit(df, ["f"])
    with pytest.raises(ValueError, match="label"):
        LambdaRankRanker().fit(df.drop(columns="label").sort_values("user_idx"), ["f"])
    with pytest.raises(RuntimeError):
        LambdaRankRanker().predict(df)
