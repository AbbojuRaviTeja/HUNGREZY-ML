import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.model_registry.bundle import (
    BundleIntegrityError,
    build_bundle,
    latest_version,
    load_bundle,
    save_bundle,
)
from hungrezy_ml.service.schemas.common import PreferenceUpdate, RecommendationFilters
from hungrezy_ml.service.services.engine import RecommendationEngine
from recsys_helpers import clustered_matrix

CLOSED = "b7"


def synthetic_data():
    full = clustered_matrix()
    coo = full.tocoo()
    inter = pd.DataFrame(
        {
            "user_id": [f"u{u}" for u in coo.row],
            "business_id": [f"b{i}" for i in coo.col],
            "rating": coo.data.astype("int8"),
        }
    )
    rest = pd.DataFrame(
        {
            "business_id": [f"b{i}" for i in range(21)],  # b20 has no interactions
            "name": [f"Place {i}" for i in range(21)],
            "city": ["Philadelphia" if i < 10 else "Tampa" for i in range(21)],
            "state": ["PA" if i < 10 else "FL" for i in range(21)],
            # pizza places in Philadelphia, sushi places in Tampa
            "latitude": [39.95 + i * 0.001 if i < 10 else 27.95 + i * 0.001 for i in range(21)],
            "longitude": [-75.16 if i < 10 else -82.45 for i in range(21)],
            "stars": [4.0] * 21,
            "review_count": [10] * 21,
            "is_open": [0 if f"b{i}" == CLOSED else 1 for i in range(21)],
            "price_range": [1.0 if i < 10 else 3.0 for i in range(21)],
            "cuisines": [
                ["Pizza", "Italian"] if i < 10 else ["Sushi Bars", "Japanese"] for i in range(21)
            ],
        }
    )
    return inter, rest


@pytest.fixture(scope="module")
def bundle():
    inter, rest = synthetic_data()
    return build_bundle(inter, rest, version="vtest", als_factors=4, als_iterations=10)


@pytest.fixture
def engine(bundle):
    return RecommendationEngine(bundle)


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine=engine)) as c:
        yield c


# ---------------------------------------------------------------- bundle


def test_bundle_contents(bundle):
    assert bundle.n_users == 20
    assert bundle.n_items == 21  # includes the restaurant with no interactions
    assert bundle.train.shape == (20, 21)
    assert bundle.metadata()["n_interactions"] == bundle.train.nnz


def test_save_load_roundtrip_and_integrity(bundle, tmp_path):
    out = save_bundle(bundle, tmp_path)
    assert latest_version(tmp_path) == out
    loaded = load_bundle(out)
    np.testing.assert_allclose(loaded.als.item_factors_, bundle.als.item_factors_)
    with pytest.raises(FileExistsError):
        save_bundle(bundle, tmp_path)  # versions are immutable
    (out / "bundle.joblib").write_bytes(b"tampered")
    with pytest.raises(BundleIntegrityError):
        load_bundle(out)


def test_latest_version_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_version(tmp_path)


# ---------------------------------------------------------------- engine


def _ids(items):
    return [i.business_id for i in items]


def test_known_user_personalised_and_excludes_seen(engine, bundle):
    strategy, items = engine.recommend("u0", RecommendationFilters(k=3))
    assert strategy == "personalized"
    seen = {f"b{i}" for i in bundle.train[bundle.user_ids.index("u0")].indices}
    assert not set(_ids(items)) & seen
    assert all(int(b[1:]) < 10 for b in _ids(items))  # u0 is in the pizza cluster


def test_closed_never_recommended_unless_asked(engine):
    for u in ["u0", "u1", "u2", "nobody"]:
        _, items = engine.recommend(u, RecommendationFilters(k=20))
        assert CLOSED not in _ids(items)
    _, items = engine.recommend("nobody", RecommendationFilters(k=21, include_closed=True))
    assert CLOSED in _ids(items)


def test_unknown_user_gets_popular(engine):
    strategy, items = engine.recommend("new-user", RecommendationFilters(k=5))
    assert strategy == "popular"
    assert len(items) == 5
    assert len(set(_ids(items))) == 5


def test_onboarding_preferences_cold_start(engine):
    ack = engine.update_preferences("new", PreferenceUpdate(cuisines=["Sushi Bars"], price_range=3))
    assert ack.unknown_business_ids == []
    strategy, items = engine.recommend("new", RecommendationFilters(k=5))
    assert strategy == "preferences"
    assert all(int(b[1:]) >= 10 for b in _ids(items))
    assert any("Sushi Bars" in r for r in items[0].reasons)


def test_liked_places_fold_in_and_are_excluded(engine):
    ack = engine.update_preferences(
        "fan", PreferenceUpdate(liked_business_ids=["b11", "b12", "nope"])
    )
    assert ack.unknown_business_ids == ["nope"]
    _, items = engine.recommend("fan", RecommendationFilters(k=5))
    ids = _ids(items)
    assert "b11" not in ids and "b12" not in ids
    assert all(int(b[1:]) >= 10 for b in ids)


def test_location_radius_filter(engine):
    loc = {"latitude": 39.95, "longitude": -75.16, "radius_km": 25}
    _, items = engine.recommend("nobody", RecommendationFilters(k=20, location=loc))
    assert items and all(int(b[1:]) < 10 for b in _ids(items))  # only Philadelphia
    assert all(i.distance_km is not None and i.distance_km <= 25 for i in items)


def test_price_cuisine_and_exclude_filters(engine):
    _, items = engine.recommend("nobody", RecommendationFilters(k=20, max_price=1))
    assert all(i.price_range == 1 for i in items)
    _, items = engine.recommend("nobody", RecommendationFilters(k=20, cuisines=["japanese"]))
    assert all("Japanese" in i.cuisines for i in items)
    _, items = engine.recommend(
        "nobody", RecommendationFilters(k=20, exclude_business_ids=["b1", "zzz"])
    )
    assert "b1" not in _ids(items)


def test_no_eligible_restaurants_returns_empty(engine):
    _, items = engine.recommend("u0", RecommendationFilters(k=5, cuisines=["Martian"]))
    assert items == []


def test_diversity_mixes_cuisines(engine):
    _, plain = engine.recommend("nobody", RecommendationFilters(k=4))
    _, mixed = engine.recommend("nobody", RecommendationFilters(k=4, diversity=0.9))
    kinds = lambda items: {i.cuisines[0] for i in items}  # noqa: E731
    assert len(kinds(mixed)) >= len(kinds(plain))
    assert len(kinds(mixed)) == 2


def test_scores_finite_and_sorted(engine):
    for u in ["u0", "u15", "nobody"]:
        _, items = engine.recommend(u, RecommendationFilters(k=10))
        s = [i.score for i in items]
        assert all(np.isfinite(s)) and s == sorted(s, reverse=True)


def test_batch_matches_single_for_known_users(engine):
    res = engine.recommend_batch(["u0", "u15", "ghost"], k=3)
    _, single = engine.recommend("u0", RecommendationFilters(k=3))
    assert res["u0"] == _ids(single)
    assert len(res["ghost"]) == 3 and CLOSED not in res["ghost"]


def test_similar_restaurants(engine):
    items = engine.similar_restaurants("b2", 5)
    assert "b2" not in _ids(items)
    assert all(int(b[1:]) < 10 for b in _ids(items))
    cold = engine.similar_restaurants("b20", 3)  # never interacted: content-only similarity
    assert all(int(b[1:]) >= 10 for b in _ids(cold))


def test_similar_cuisines(engine):
    pairs = engine.similar_cuisines("pizza", 3)
    assert pairs[0][0] == "Italian"
    with pytest.raises(KeyError):
        engine.similar_cuisines("Martian", 3)


# ---------------------------------------------------------------- HTTP API


def test_health_ready_model(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"ready": True, "model_version": "vtest"}
    assert client.get("/model").json()["n_items"] == 21


def test_recommendations_endpoint(client):
    r = client.get("/users/u0/recommendations", params={"k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "personalized" and len(body["items"]) == 3


def test_recommendations_with_location_and_cuisine(client):
    r = client.get(
        "/users/nobody/recommendations",
        params={"lat": 27.96, "lon": -82.45, "radius_km": 20, "cuisine": ["Sushi Bars"], "k": 5},
    )
    assert r.status_code == 200
    assert all(i["city"] == "Tampa" for i in r.json()["items"])


@pytest.mark.parametrize(
    "params",
    [{"k": 0}, {"k": 101}, {"lat": 100, "lon": 0}, {"lat": 10}, {"max_price": 5}, {"diversity": 2}],
)
def test_recommendations_validation_errors(client, params):
    assert client.get("/users/u0/recommendations", params=params).status_code == 422


def test_preferences_endpoint_roundtrip(client):
    r = client.put("/users/zed/preferences", json={"cuisines": [" Pizza "], "price_range": 1})
    assert r.status_code == 200 and r.json()["cuisines"] == ["Pizza"]
    rec = client.get("/users/zed/recommendations", params={"k": 3}).json()
    assert rec["strategy"] == "preferences"


@pytest.mark.parametrize(
    "body",
    [{"price_range": 9}, {"cuisines": ["x" * 65]}, {"unexpected": 1}, {"liked_business_ids": "b1"}],
)
def test_preferences_validation(client, body):
    assert client.put("/users/zed/preferences", json=body).status_code == 422


def test_batch_endpoint(client):
    r = client.post("/recommendations/batch", json={"user_ids": ["u0", "x"], "k": 2})
    assert r.status_code == 200 and set(r.json()["results"]) == {"u0", "x"}
    assert client.post("/recommendations/batch", json={"user_ids": []}).status_code == 422


def test_similar_and_cuisine_endpoints(client):
    assert client.get("/restaurants/b3/similar", params={"k": 2}).status_code == 200
    assert client.get("/restaurants/nope/similar").status_code == 404
    r = client.get("/cuisines/Japanese/restaurants", params={"k": 3})
    assert r.status_code == 200 and len(r.json()["items"]) == 3
    assert client.get("/cuisines/Pizza/similar").json()[0]["cuisine"] == "Italian"
    assert client.get("/cuisines/Martian/similar").status_code == 404


def test_app_without_model_is_alive_but_not_ready(tmp_path):
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").json() == {"ready": False, "model_version": None}
        assert c.get("/users/u0/recommendations").status_code == 503


def test_app_loads_latest_bundle_from_disk(bundle, tmp_path):
    save_bundle(bundle, tmp_path)
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/ready").json()["model_version"] == "vtest"
        meta = json.loads((tmp_path / "vtest" / "metadata.json").read_text())
        assert c.get("/model").json()["n_users"] == meta["n_users"]


def test_default_versions_are_unique_and_time_sorted():
    inter, rest = synthetic_data()
    a = build_bundle(inter, rest, als_factors=2, als_iterations=1).version
    b = build_bundle(inter, rest, als_factors=2, als_iterations=1).version
    assert a != b and sorted([b, a]) == [a, b]


def test_versions_stay_ordered_even_within_one_clock_tick():
    # Regression: Windows clocks tick in steps of milliseconds; names must still sort.
    from hungrezy_ml.service.model_registry.bundle import new_version

    names = [new_version() for _ in range(5_000)]
    assert names == sorted(names) and len(set(names)) == len(names)


def test_dismissed_restaurants_are_never_recommended_to_known_users():
    from hungrezy_ml.recsys.signals import SignalConfig

    inter, rest = synthetic_data()
    inter = inter.assign(last_ts=pd.Timestamp("2019-01-01"))
    base = RecommendationEngine(build_bundle(inter, rest, als_factors=4, version="vbase"))
    f = RecommendationFilters(k=5)
    _, top = base.recommend("u0", f)
    target = top[0].business_id
    app = pd.DataFrame(
        {
            "user_id": ["u0"],
            "business_id": [target],
            "event_type": ["dismiss"],
            "event_ts": [pd.Timestamp("2019-02-01")],
        }
    )
    b = build_bundle(
        inter, rest, als_factors=4, version="vsig", app_events=app, signal_config=SignalConfig()
    )
    uidx = b.user_ids.index("u0")
    tidx = b.items["business_id"].tolist().index(target)
    assert b.blocked is not None and b.blocked[uidx, tidx] == 1
    # 1-2 star ratings are blocked too (and already excluded as seen).
    low = inter[inter["rating"] <= 2]
    assert b.blocked.nnz == len(low) + 1
    _, recs = RecommendationEngine(b).recommend("u0", f)
    assert target not in [r.business_id for r in recs]


def test_hour_of_day_moves_places_busy_at_that_hour_up():
    inter, rest = synthetic_data()
    ids = rest["business_id"].tolist()
    night, morning = ids[0], ids[1]
    ck = pd.DataFrame(
        {
            "business_id": [night] * 50 + [morning] * 50,
            "checkin_ts": pd.to_datetime(["2019-01-01 22:00"] * 50 + ["2019-01-01 08:00"] * 50),
        }
    )
    eng = RecommendationEngine(build_bundle(inter, rest, als_factors=4, checkins=ck))

    def rank(hour):
        _, recs = eng.recommend("nobody", RecommendationFilters(k=len(ids), hour=hour))
        order = [r.business_id for r in recs]
        return order.index(night), order.index(morning)

    n22, m22 = rank(22)
    n8, m8 = rank(8)
    # Each place climbs at its own busy hour (time is one signal of several, 15%)
    assert n22 < n8 and m8 < m22
