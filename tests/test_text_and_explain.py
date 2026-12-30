import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient

from hungrezy_ml.nlp.semantic import LsaEmbedder, SemanticIndex, restaurant_text
from hungrezy_ml.nlp.sentiment import (
    SentimentAggregator,
    SentimentModel,
    aspect_sentences,
    weak_labels,
)
from hungrezy_ml.recsys.explain import als_contributions, aspect_highlights, aspect_means
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.model_registry.bundle import build_bundle
from hungrezy_ml.service.schemas.common import RecommendationFilters
from hungrezy_ml.service.services.engine import RecommendationEngine
from test_service import synthetic_data

# ---------------------------------------------------------------- sentiment

POS = [
    "Amazing food and friendly staff, will come back",
    "Delicious dishes, great service, loved it",
    "Fantastic meal, the waiter was attentive and kind",
    "Great value, tasty food, lovely atmosphere",
    "Excellent flavors and quick service, highly recommend",
    "Loved the cozy decor and the delicious food",
] * 5
NEG = [
    "Terrible food and rude staff, never again",
    "Bland dishes, awful service, waited forever",
    "Disgusting meal, the waiter was rude and slow",
    "Overpriced, tasteless food, dirty and loud",
    "Horrible flavors and slow service, avoid",
    "Hated the noisy room and the cold bland food",
] * 5


@pytest.fixture(scope="module")
def sentiment_model():
    return SentimentModel(min_df=1).fit(POS + NEG + ["It was ok"], [5] * 30 + [1] * 30 + [3])


def test_weak_labels_drop_three_star_reviews():
    assert weak_labels([5, 4, 3, 2, 1, np.nan]).tolist() == [1, 1, -1, 0, 0, -1]


def test_sentiment_separates_unseen_reviews(sentiment_model):
    test = ["great friendly service and delicious food", "rude staff and bland food, avoid"]
    p = sentiment_model.predict_proba(test)
    assert p[0] > 0.5 > p[1]
    m = sentiment_model.evaluate(test * 2, [5, 1, 4, 2])
    assert m["roc_auc"] == 1.0 and m["n"] == 4
    terms = sentiment_model.top_terms(5)
    assert set(terms) == {"positive", "negative"} and len(terms["positive"]) == 5


def test_fit_requires_both_classes():
    with pytest.raises(ValueError):
        SentimentModel(min_df=1).fit(["good", "fine"], [5, 3])


def test_aspect_sentences_tag_each_sentence():
    pairs = aspect_sentences("The food was delicious. Our waiter was rude! Nice day.")
    assert pairs == [("food", "The food was delicious."), ("service", "Our waiter was rude!")]


def test_aggregator_shrinks_and_keeps_unknown_aspects_unknown(sentiment_model):
    agg = SentimentAggregator(sentiment_model)
    agg.update(
        ["a", "a", "b"],
        [
            "The food was delicious. The waiter was friendly.",
            "Delicious food again.",
            "Rude waiter, slow service.",
        ],
    )
    out = agg.result(prior_strength=1.0).set_index("business_id")
    assert out.loc["a", "food_n"] == 2 and out.loc["b", "food_n"] == 0
    assert np.isnan(out.loc["b", "food_score"])  # never mentioned: unknown, not average
    assert out.loc["a", "service_score"] > out.loc["b", "service_score"]
    assert out.loc["a", "overall_n"] == 2
    # Shrinkage: with prior 0 a single mention is its raw probability; with a prior it
    # moves towards the aspect mean.
    raw = agg.result(prior_strength=0.0).set_index("business_id")
    mu = (raw["service_score"] * raw["service_n"]).sum() / raw["service_n"].sum()
    assert abs(out.loc["b", "service_score"] - mu) < abs(raw.loc["b", "service_score"] - mu)


def test_aspect_highlights_need_evidence_and_margin():
    df = pd.DataFrame(
        {"service_score": [0.9, 0.95, 0.5], "service_n": [10, 2, 10]}, index=["a", "b", "c"]
    )
    means = aspect_means(df)
    assert means["service"] == pytest.approx((9 + 1.9 + 5) / 22)
    assert aspect_highlights(df.loc["a"], means)[0][0] == "service"
    assert aspect_highlights(df.loc["b"], means) == []  # only 2 mentions
    assert aspect_highlights(df.loc["c"], means) == []  # below average


# ---------------------------------------------------------------- semantic search


def test_lsa_matches_related_words_without_shared_terms():
    docs = [
        "ramen noodles japanese broth",
        "noodles pho vietnamese broth",
        "pho noodles soup",
        "pizza italian cheese oven",
        "pasta italian cheese",
        "steak grill beef",
    ]
    idx = SemanticIndex(LsaEmbedder(dim=3)).fit(pd.DataFrame({"name": docs}))
    # "ramen" never co-occurs with "pho", but both co-occur with "noodles" and "broth".
    s = idx.query_scores("pho")
    assert s[0] > s[3] and s[0] > s[5]
    np.testing.assert_allclose(np.linalg.norm(idx.embeddings_, axis=1), 1.0)
    with pytest.raises(ValueError):
        idx.query_scores("  ")


def test_restaurant_text_uses_attributes_in_words():
    row = pd.Series(
        {
            "name": "Casa",
            "categories": np.array(["Mexican", "Bars"]),
            "outdoor_seating": np.True_,
            "delivery": pd.NA,
            "alcohol": "full_bar",
            "price_range": 1.0,
        }
    )
    text = restaurant_text(row)
    assert "Mexican" in text and "outdoor seating" in text and "full bar" in text
    assert "cheap" in text and "delivery" not in text


# ---------------------------------------------------------------- ALS explanation


def test_als_contributions_sum_exactly_to_the_score():
    rng = np.random.default_rng(0)
    r = sp.random(30, 25, density=0.2, random_state=1, format="csr")
    r.data = rng.uniform(0.5, 2.0, r.nnz)
    als = ALSRecommender(factors=6, iterations=8, alpha=5.0, reg=0.2).fit(r)
    for u in range(5):
        items, values = r[u].indices, r[u].data
        for target in range(25):
            total, parts = als_contributions(als, items, values, target)
            assert total == pytest.approx(als.score(np.array([u]))[0, target], abs=1e-9)
            assert sum(p.contribution for p in parts) == pytest.approx(total)
            assert [p.contribution for p in parts] == sorted(
                (p.contribution for p in parts), reverse=True
            )
    # Fold-in users are explained by the same formula.
    x = als.fold_in(np.array([1, 4]), np.array([1.0, 2.0]))
    total, _ = als_contributions(als, np.array([1, 4]), np.array([1.0, 2.0]), 7)
    assert total == pytest.approx(float(x @ als.item_factors_[7]))
    assert als_contributions(als, np.array([], dtype=int), np.array([]), 0) == (0.0, [])


# ---------------------------------------------------------------- service


@pytest.fixture(scope="module")
def engine(sentiment_model):
    inter, rest = synthetic_data()
    agg = SentimentAggregator(sentiment_model)
    ids = rest["business_id"].tolist()
    agg.update(
        # 20 mentions each: enough evidence to overcome the prior (5 pseudo-mentions).
        [ids[0]] * 20 + [ids[1]] * 20,
        ["The waiter was friendly and attentive."] * 20 + ["The waiter was rude."] * 20,
    )
    b = build_bundle(inter, rest, als_factors=4, version="vtext", sentiment=agg.result())
    return RecommendationEngine(b)


def test_search_endpoint_finds_cuisine_from_free_text(engine):
    with TestClient(create_app(engine=engine)) as c:
        r = c.get("/search", params={"q": "italian pizza", "k": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["items"] and all("Pizza" in i["cuisines"] for i in body["items"])
        assert body["items"][0]["reasons"] == ["Matches your search"]
        assert c.get("/search", params={"q": "  "}).status_code == 422
        assert 'strategy="search"' in c.get("/metrics").text


def test_explanation_for_known_user_names_past_places(engine):
    user = "u0"
    _, recs = engine.recommend(user, RecommendationFilters(k=3))
    with TestClient(create_app(engine=engine)) as c:
        r = c.get(f"/users/{user}/recommendations/{recs[0].business_id}/explanation")
        assert r.status_code == 200
        body = r.json()
    liked = [x for x in body["reasons"] if x["kind"] == "liked_similar"]
    assert liked and body["als_score"] is not None
    assert all(0 < x["weight"] <= 1 for x in liked)
    seen = set(
        engine.bundle.items["business_id"].iloc[
            engine.bundle.train[engine.user_index[user]].indices
        ]
    )
    assert {x["business_id"] for x in liked} <= seen


def test_explanation_mentions_praised_aspect_and_404s(engine):
    ids = engine.bundle.items["business_id"].tolist()
    with TestClient(create_app(engine=engine)) as c:
        good = c.get(f"/users/nobody/recommendations/{ids[0]}/explanation").json()
        bad = c.get(f"/users/nobody/recommendations/{ids[1]}/explanation").json()
        assert c.get("/users/nobody/recommendations/zzz/explanation").status_code == 404
    assert any(x["kind"] == "aspect" and "service" in x["text"] for x in good["reasons"])
    assert not any(x["kind"] == "aspect" for x in bad["reasons"])
    assert good["als_score"] is None  # no history: no collaborative part


def test_v1_explanation_uses_the_backend_profile(engine):
    ids = engine.bundle.items["business_id"].tolist()
    body = {
        "user_id": "app-user",
        "k": 5,
        "profile": {
            "interactions": [
                {
                    "business_id": ids[2],
                    "type": "SAVE",
                    "weight": 3.0,
                    "timestamp": "2026-12-20T10:00:00Z",
                }
            ]
        },
    }
    with TestClient(create_app(engine=engine)) as c:
        r = c.post(f"/v1/restaurants/{ids[3]}/explanation", json=body)
    assert r.status_code == 200, r.text
    liked = [x for x in r.json()["reasons"] if x["kind"] == "liked_similar"]
    assert [x["business_id"] for x in liked] in ([ids[2]], [])
