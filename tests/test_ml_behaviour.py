"""ML behaviour tests: invariants that must hold for EVERY response, checked over many
randomised requests against a 3-city synthetic world (plus restaurants nobody has visited).

The invariants are properties, not expected values: finite scores, no duplicates, exclusions
and hard filters respected, correct order and ranks, fallbacks for new users, metadata-only
restaurants reachable. Also: reproducibility of bundles (same data + seed = same model)."""

import copy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.evaluation.hybrid_study import synthetic_geo_world
from hungrezy_ml.recsys.context import haversine_km
from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.core.config import Settings
from hungrezy_ml.service.model_registry.bundle import (
    build_bundle,
    data_fingerprint,
    load_bundle,
    save_bundle,
)
from hungrezy_ml.service.schemas.common import RecommendationFilters
from hungrezy_ml.service.services.engine import RecommendationEngine

N_NEW = 6  # restaurants with metadata only


def world():
    inter, rest, _ = synthetic_geo_world(n_users=300, n_items=240, visits_per_user=15, seed=3)
    rng = np.random.default_rng(3)
    rest = rest.copy()
    rest.loc[rng.choice(len(rest), 20, replace=False), "is_open"] = 0
    rest.loc[rng.choice(len(rest), 15, replace=False), "price_range"] = np.nan  # unknown price
    new = rest.sample(N_NEW, random_state=1).copy()
    new["business_id"] = [f"new{i}" for i in range(N_NEW)]
    new["is_open"] = 1
    new["review_count"] = 0
    return inter, pd.concat([rest, new], ignore_index=True)


@pytest.fixture(scope="module")
def data():
    return world()


@pytest.fixture(scope="module")
def bundle(data):
    inter, rest = data
    return build_bundle(inter, rest, version="vprop", als_factors=8, semantic_dim=None, seed=7)


@pytest.fixture(scope="module")
def client(bundle):
    app = create_app(
        engine=RecommendationEngine(bundle),
        settings=Settings(env="test", warmup=False, cache_ttl_s=0),
    )
    with TestClient(app) as c:
        yield c


def random_request(rng, rest, known_users, cuisines):
    body: dict = {"k": int(rng.integers(1, 30))}
    kind = rng.choice(["known", "new", "sparse", "onboarding"])
    if kind == "known":
        body["user_id"] = str(rng.choice(known_users))
    else:
        body["user_id"] = f"app:{rng.integers(1e9)}"
    if kind == "sparse":
        ids = rng.choice(rest["business_id"], int(rng.integers(1, 4)), replace=False)
        body["interactions"] = [{"restaurant_id": str(b), "weight": 1.0} for b in ids]
    if kind == "onboarding" or rng.random() < 0.3:
        body["cuisines"] = [str(c) for c in rng.choice(cuisines, int(rng.integers(1, 3)))]
    if rng.random() < 0.5:
        r = rest.iloc[int(rng.integers(len(rest)))]
        body["location"] = {"latitude": float(r.latitude), "longitude": float(r.longitude)}
        if rng.random() < 0.7:
            body["radius_km"] = float(rng.choice([1, 3, 10, 50]))
    if rng.random() < 0.4:
        lo = int(rng.integers(1, 5))
        body["price_range"] = {"min": lo, "max": int(rng.integers(lo, 5))}
    if rng.random() < 0.5:
        body["exclude_restaurant_ids"] = [
            str(b) for b in rng.choice(rest["business_id"], int(rng.integers(1, 40)), replace=False)
        ]
    if rng.random() < 0.3:
        body["include_closed"] = True
    if rng.random() < 0.3:
        body["hour"] = int(rng.integers(0, 24))
    if rng.random() < 0.3:
        body["diversity"] = float(rng.choice([0.2, 0.5, 1.0]))
    return body


def check_invariants(body, res, rest, visited):
    items = res["items"]
    ids = [i["restaurant_id"] for i in items]
    assert len(ids) <= body["k"]
    assert len(ids) == len(set(ids)), "duplicate restaurant"
    assert [i["rank"] for i in items] == list(range(1, len(items) + 1))
    scores = np.array([i["score"] for i in items], dtype=float)
    assert np.isfinite(scores).all()
    if body.get("diversity", 0) == 0:
        assert (np.diff(scores) <= 1e-12).all(), "not ordered by score"
    assert not set(ids) & set(body.get("exclude_restaurant_ids", []))
    assert not set(ids) & visited.get(body["user_id"], set()), "visited item shown again"
    assert not set(ids) & {i["restaurant_id"] for i in body.get("interactions", [])}
    rows = rest.loc[ids]
    if not body.get("include_closed"):
        assert (rows["is_open"] == 1).all(), "closed restaurant returned"
    if "price_range" in body:
        p = rows["price_range"]
        lo, hi = body["price_range"]["min"], body["price_range"]["max"]
        assert (p.isna() | ((p >= lo) & (p <= hi))).all(), "price filter violated"
    if "radius_km" in body:
        loc = body["location"]
        d = haversine_km(
            loc["latitude"],
            loc["longitude"],
            rows["latitude"].to_numpy(),
            rows["longitude"].to_numpy(),
        )
        assert (d <= body["radius_km"] + 1e-6).all(), "radius violated"
    for i in items:
        for name, v in i["features"].items():
            if v is not None:
                assert np.isfinite(v)
                if name != "distance_km":
                    assert -1e-9 <= v <= 1 + 1e-9, (name, v)
        assert i["source"] in i["nominated_by"]


@pytest.mark.parametrize("mode", ["personalized", "hybrid", "content", "collaborative"])
def test_invariants_hold_over_random_requests(client, data, mode):
    inter, rest = data
    rest = rest.set_index("business_id")
    visited = inter.groupby("user_id")["business_id"].agg(set).to_dict()
    cuisines = sorted({c for cs in rest["cuisines"] for c in cs})
    rng = np.random.default_rng(
        {"personalized": 1, "hybrid": 2, "content": 3, "collaborative": 4}[mode]
    )
    users = inter["user_id"].unique()
    nonempty = scorable = 0
    for _ in range(60):
        body = random_request(rng, rest.reset_index(), users, cuisines)
        r = client.post(f"/recommendations/{mode}", json=body)
        assert r.status_code == 200, (body, r.text)
        res = r.json()
        check_invariants(body, res, rest, visited)
        nonempty += bool(res["items"])
        scorable += res["strategy"] != "unavailable"
        if res["strategy"] == "unavailable":
            assert mode in ("content", "collaborative") and res["items"] == []
    # the random filters are not so tight that every scorable request comes back empty
    assert scorable >= 20 and nonempty >= 0.5 * scorable


def test_every_unseen_user_gets_a_fallback(client):
    for i in range(20):
        r = client.post(
            "/recommendations/personalized", json={"user_id": f"app:brand-new-{i}", "k": 10}
        ).json()
        assert r["strategy"] == "new_user_popularity" and len(r["items"]) == 10


def test_new_restaurants_are_recommended_from_metadata(client, data):
    _, rest = data
    new = rest[rest["business_id"].str.startswith("new")]
    found = set()
    for _, r in new.iterrows():
        res = client.post(
            "/recommendations/content",
            json={
                "user_id": "app:meta",
                "k": 30,
                "cuisines": list(r["cuisines"]),
                "price_range": {"min": int(r.price_range), "max": int(r.price_range)},
                "location": {"latitude": r.latitude, "longitude": r.longitude},
                "radius_km": 3,
            },
        ).json()
        found |= {i["restaurant_id"] for i in res["items"]} & set(new["business_id"])
        sim = client.post(
            "/recommendations/similar", json={"restaurant_id": r.business_id, "k": 5}
        ).json()
        assert len(sim["items"]) == 5  # a metadata-only restaurant has neighbours too
    assert len(found) >= N_NEW // 2, found


def test_unknown_user_on_collaborative_is_unavailable_not_substituted(client):
    r = client.post("/recommendations/collaborative", json={"user_id": "app:ghost"}).json()
    assert r["strategy"] == "unavailable" and r["items"] == []


def test_batch_matches_single_requests(client, data):
    inter, _ = data
    users = list(inter["user_id"].unique()[:5])
    batch = client.post("/recommendations/batch", json={"user_ids": users, "k": 5})
    assert batch.status_code == 200
    for u in users:
        single = client.get(f"/users/{u}/recommendations", params={"k": 5}).json()
        assert batch.json()["results"][u] == [i["business_id"] for i in single["items"]]


# ------------------------------------------------------------------ reproducibility


def test_same_data_and_seed_give_the_same_model(data, bundle):
    inter, rest = data
    again = build_bundle(inter, rest, version="vprop2", als_factors=8, semantic_dim=None, seed=7)
    np.testing.assert_allclose(again.als.item_factors_, bundle.als.item_factors_, rtol=1e-6)
    np.testing.assert_allclose(again.popularity.item_scores_, bundle.popularity.item_scores_)
    assert again.dataset_fingerprint == bundle.dataset_fingerprint
    assert again.params == bundle.params
    e1, e2 = RecommendationEngine(bundle), RecommendationEngine(again)
    f = RecommendationFilters(k=10)
    for u in inter["user_id"].unique()[:10]:
        a = [(i.business_id, round(i.score, 9)) for i in e1.recommend(u, f)[1]]
        b = [(i.business_id, round(i.score, 9)) for i in e2.recommend(u, f)[1]]
        assert a and a == b


def test_dataset_fingerprint_tracks_content_not_order(data):
    inter, rest = data
    fp = data_fingerprint(inter, rest)
    assert data_fingerprint(inter.sample(frac=1, random_state=0), rest[rest.columns[::-1]]) == fp
    changed = inter.copy()
    changed.loc[0, "rating"] = 6 - changed.loc[0, "rating"]
    assert data_fingerprint(changed, rest) != fp
    assert data_fingerprint(inter.iloc[1:], rest) != fp


def test_saved_artifact_is_versioned_and_round_trips(tmp_path, bundle):
    b = copy.copy(bundle)
    out = save_bundle(b, tmp_path)
    loaded = load_bundle(out)
    meta = loaded.metadata()
    assert meta["version"] == "vprop" and meta["dataset_fingerprint"] == b.dataset_fingerprint
    assert meta["params"]["seed"] == 7 and meta["library_versions"]["numpy"]
    np.testing.assert_array_equal(loaded.als.item_factors_, bundle.als.item_factors_)
