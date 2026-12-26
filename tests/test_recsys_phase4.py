import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from hungrezy_ml.recsys.base import build_matrix, top_k, user_means
from hungrezy_ml.recsys.content import (
    ContentBasedRecommender,
    cuisine_similarity,
    item_documents,
    preference_tokens,
)
from hungrezy_ml.recsys.popularity import PopularityRecommender, bayesian_weighted_rating
from hungrezy_ml.recsys.tfidf import TfidfFromScratch, cosine_similarity_rows, l2_normalize_rows
from recsys_helpers import (
    N_ITEMS,
    assert_valid_recommendations,
    cluster_docs,
    clustered_matrix,
    in_own_cluster,
)

# ---------------------------------------------------------------- base / top_k


def test_build_matrix_and_duplicates():
    df = pd.DataFrame({"user_idx": [0, 1], "item_idx": [2, 0], "rating": [5, 3]})
    m = build_matrix(df, 2, 3)
    assert m.shape == (2, 3)
    assert m[0, 2] == 5
    assert build_matrix(df, 2, 3, value_col=None)[1, 0] == 1
    with pytest.raises(ValueError, match="duplicate"):
        build_matrix(pd.concat([df, df]), 2, 3)


def test_top_k_orders_and_excludes():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    excl = sp.csr_matrix(([1], ([0], [1])), shape=(1, 4))
    items, scores = top_k(s, 2, exclude=excl)
    assert items.tolist() == [[3, 2]]
    assert scores.tolist() == [[0.7, 0.5]]


def test_top_k_eligible_mask_and_padding():
    s = np.array([[3.0, 2.0, 1.0]])
    items, scores = top_k(s, 5, eligible=np.array([True, False, True]))
    assert items.tolist() == [[0, 2, -1, -1, -1]]
    assert np.isneginf(scores[0, 2:]).all()


def test_top_k_ties_are_deterministic():
    items, _ = top_k(np.zeros((1, 6)), 3)
    assert items.tolist() == [[0, 1, 2]]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_top_k_rejects_nan_and_inf(bad):
    with pytest.raises(ValueError):
        top_k(np.array([[1.0, bad]]), 1)


def test_top_k_rejects_bad_k_and_shape():
    with pytest.raises(ValueError):
        top_k(np.ones((1, 3)), 0)
    with pytest.raises(ValueError):
        top_k(np.ones(3), 1)


def test_user_means_cold_user_gets_global_mean():
    m = sp.csr_matrix(np.array([[4, 2], [0, 0]], dtype=np.float32))
    np.testing.assert_allclose(user_means(m), [3.0, 3.0])


# ---------------------------------------------------------------- popularity & Bayesian


def test_bayesian_weighted_rating_formula():
    # item0: 1 rating of 5; item1: 100 ratings averaging 4.5; global mean 3, m = 10
    wr = bayesian_weighted_rating(np.array([5.0, 450.0]), np.array([1, 100]), m=10, global_mean=3.0)
    assert wr[0] == pytest.approx(1 / 11 * 5 + 10 / 11 * 3)
    assert wr[1] == pytest.approx(100 / 110 * 4.5 + 10 / 110 * 3)
    assert wr[1] > wr[0]  # the many-reviews item wins, unlike the raw mean


def test_bayesian_limits():
    wr = bayesian_weighted_rating(np.array([0.0, 5e6]), np.array([0, 1e6]), m=5, global_mean=3.5)
    assert wr[0] == pytest.approx(3.5)  # no data -> prior
    assert wr[1] == pytest.approx(5.0, abs=1e-4)  # lots of data -> sample mean
    with pytest.raises(ValueError):
        bayesian_weighted_rating(np.ones(1), np.ones(1), m=-1, global_mean=3)


@pytest.mark.parametrize("method", ["count", "mean", "bayesian"])
def test_popularity_recommendations_are_valid(method):
    train = clustered_matrix()
    model = PopularityRecommender(method).fit(train)
    users = np.arange(train.shape[0])
    items, scores = model.recommend(users, k=5)
    assert_valid_recommendations(items, scores, k=5, n_items=N_ITEMS, seen=train[users])


def test_popularity_count_is_same_for_everyone_and_correct():
    train = clustered_matrix()
    model = PopularityRecommender("count").fit(train)
    np.testing.assert_array_equal(model.score([0])[0], np.diff(train.tocsc().indptr))
    np.testing.assert_array_equal(model.score([0]), model.score([5]))


def test_popularity_unknown_method():
    with pytest.raises(ValueError):
        PopularityRecommender("random")


def test_not_fitted_and_bad_user():
    with pytest.raises(RuntimeError):
        PopularityRecommender().recommend([0])
    model = PopularityRecommender().fit(clustered_matrix())
    with pytest.raises(IndexError):
        model.recommend([999])


# ---------------------------------------------------------------- TF-IDF from scratch


DOCS = [["pizza", "italian", "pizza"], ["sushi", "japanese"], ["pizza", "bar"], []]


def test_tfidf_matches_sklearn():
    ours = TfidfFromScratch().fit_transform(DOCS).toarray()
    sk = TfidfVectorizer(analyzer=lambda d: d, smooth_idf=True, norm="l2")
    theirs = sk.fit_transform(DOCS).toarray()
    order = [sk.vocabulary_[t] for t in sorted(sk.vocabulary_)]
    np.testing.assert_allclose(ours, theirs[:, order], atol=1e-12)


def test_tfidf_rows_unit_norm_and_empty_doc_is_zero():
    x = TfidfFromScratch().fit_transform(DOCS)
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    np.testing.assert_allclose(norms[:3], 1.0)
    assert norms[3] == 0.0
    assert np.isfinite(x.data).all()


def test_tfidf_rare_term_weighs_more():
    t = TfidfFromScratch().fit(DOCS)
    assert t.idf_[t.vocabulary_["sushi"]] > t.idf_[t.vocabulary_["pizza"]]


def test_tfidf_unseen_terms_ignored_and_min_df():
    t = TfidfFromScratch(min_df=2).fit(DOCS)
    assert list(t.vocabulary_) == ["pizza"]
    assert t.transform([["unknown"]]).nnz == 0
    with pytest.raises(RuntimeError):
        TfidfFromScratch().transform(DOCS)
    with pytest.raises(ValueError):
        TfidfFromScratch(min_df=0)


def test_cosine_similarity_rows():
    a = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]))
    sim = cosine_similarity_rows(a, a)
    assert sim[0, 0] == pytest.approx(1.0)
    assert sim[0, 1] == pytest.approx(1 / np.sqrt(2))
    assert sim[2].tolist() == [0.0, 0.0, 0.0]  # zero vector: no NaN
    assert np.allclose(l2_normalize_rows(a).toarray()[1], [1 / np.sqrt(2)] * 2)


# ---------------------------------------------------------------- content-based


def test_content_based_recommends_own_cluster():
    train = clustered_matrix()
    model = ContentBasedRecommender(cluster_docs()).fit(train)
    users = np.arange(train.shape[0])
    items, scores = model.recommend(users, k=3)
    assert_valid_recommendations(items, scores, k=3, n_items=N_ITEMS, seen=train[users])
    for u in users:
        assert in_own_cluster(u, items[u]).all()


def test_content_profile_from_onboarding_preferences():
    model = ContentBasedRecommender(cluster_docs()).fit(clustered_matrix())
    prof = model.profile_from_tokens(preference_tokens(["Sushi"], price_range=3))
    scores = model.score_profiles(prof)[0]
    assert scores[10:].min() > scores[:10].max()


def test_content_user_with_identical_ratings_still_gets_profile():
    train = sp.csr_matrix(([5.0, 5.0], ([0, 0], [10, 11])), shape=(2, N_ITEMS))
    model = ContentBasedRecommender(cluster_docs()).fit(train)
    s = model.score([0])[0]
    assert np.isfinite(s).all()
    assert s[12] > s[0]


def test_content_cold_user_scores_are_finite_zero():
    train = sp.csr_matrix(([5.0], ([0], [0])), shape=(2, N_ITEMS))
    model = ContentBasedRecommender(cluster_docs()).fit(train)
    assert np.all(model.score([1]) == 0.0)


def test_similar_items_excludes_self():
    model = ContentBasedRecommender(cluster_docs()).fit(clustered_matrix())
    items, _ = model.similar_items(3, k=5)
    assert 3 not in items[0]
    assert (items[0] < 10).all()
    with pytest.raises(IndexError):
        model.similar_items(99)


def test_content_requires_matching_docs():
    with pytest.raises(ValueError):
        ContentBasedRecommender([["a"]]).fit(clustered_matrix())


def test_item_documents_from_processed_restaurants():
    df = pd.DataFrame(
        {
            "cuisines": [["Thai Food"], []],
            "price_range": [2.0, np.nan],
            "delivery": [True, None],
            "takeout": [None, None],
            "outdoor_seating": [False, None],
            "good_for_kids": [None, None],
            "reservations": [None, None],
            "alcohol": ["full_bar", None],
            "wifi": [None, None],
            "noise_level": [None, None],
        }
    )
    docs = item_documents(df)
    assert docs[0] == ["cuisine=thai_food", "price=2", "delivery", "alcohol=full_bar"]
    assert docs[1] == []


def test_cuisine_similarity():
    df = pd.DataFrame(
        {"cuisines": [["Ramen", "Japanese"]] * 5 + [["Pizza"]] * 5 + [["Japanese"]] * 5}
    )
    sim = cuisine_similarity(df, min_restaurants=5)
    assert sim.loc["Ramen", "Japanese"] == pytest.approx(5 / np.sqrt(5 * 10))
    assert sim.loc["Ramen", "Pizza"] == 0.0
    assert np.allclose(np.diag(sim), 1.0)


def test_item_documents_after_parquet_roundtrip(tmp_path):
    # Regression: Parquet returns list columns as numpy arrays, not Python lists.
    df = pd.DataFrame({"cuisines": [["Thai", "Noodles"], []], "price_range": [2.0, np.nan]})
    df.to_parquet(tmp_path / "r.parquet")
    back = pd.read_parquet(tmp_path / "r.parquet")
    assert isinstance(back["cuisines"].iloc[0], np.ndarray)
    assert item_documents(back) == [["cuisine=thai", "cuisine=noodles", "price=2"], []]
