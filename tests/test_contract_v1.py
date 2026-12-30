"""Tests for the v1 contract with HUNGREZY-B (spec: HUNGREZY-B/src/recommendations/ml.contract.ts)."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.model_registry.bundle import build_bundle
from hungrezy_ml.service.schemas.contract_v1 import HALF_LIFE_DAYS, MlInteraction, decayed_weights
from hungrezy_ml.service.services.engine import RecommendationEngine
from test_service import CLOSED, synthetic_data

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def client():
    inter, rest = synthetic_data()
    engine = RecommendationEngine(build_bundle(inter, rest, version="vtest", als_factors=4))
    with TestClient(create_app(engine=engine)) as c:
        yield c


def body(**profile):
    """A request exactly as RecommendationsService.feed() builds it."""
    base = {"cuisines": [], "price_levels": [], "dietary": [], "interactions": []}
    return {
        "user_id": "app-user-uuid",
        "k": 5,
        "profile": base | profile,
        "exclude_business_ids": [],
    }


def ev(bid, type_="SAVE", weight=3.0, days_ago=0):
    return {
        "business_id": bid,
        "type": type_,
        "weight": weight,
        "timestamp": (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(),
    }


def ids(resp):
    return [i["business_id"] for i in resp.json()["items"]]


# ---------------------------------------------------------------- shape


def test_response_matches_backend_zod_schema(client):
    r = client.post("/v1/recommendations", json=body(cuisines=["Pizza"]))
    assert r.status_code == 200
    data = r.json()
    assert set(data) == {"model_version", "items"}
    for item in data["items"]:
        assert set(item) == {"business_id", "score", "reason", "source"}
        assert isinstance(item["business_id"], str) and isinstance(item["score"], float)
        assert item["reason"] is None or isinstance(item["reason"], str)
        assert item["source"] in SOURCES


SOURCES = {"content", "collaborative", "matrix_factorization", "popularity", "geographic"}


def test_source_follows_the_profile(client):
    hist = client.post("/v1/recommendations", json=body(interactions=[ev("b1"), ev("b2")])).json()
    assert {i["source"] for i in hist["items"]} <= SOURCES
    sim = client.get("/v1/restaurants/b2/similar", params={"k": 3}).json()
    assert {i["source"] for i in sim["items"]} == {"similarity"}


@pytest.mark.parametrize(
    "bad",
    [
        {"k": 0},
        {"k": "ten"},
        {
            "profile": {
                "interactions": [
                    {
                        "business_id": "b1",
                        "type": "LIKE",
                        "weight": 1,
                        "timestamp": "2024-01-01T00:00:00Z",
                    }
                ]
            }
        },
        {
            "profile": {
                "interactions": [
                    {"business_id": "b1", "type": "SAVE", "weight": 1, "timestamp": "yesterday"}
                ]
            }
        },
    ],
)
def test_contract_validation(client, bad):
    b = body()
    if "profile" in bad:
        b["profile"] |= bad["profile"]
    else:
        b |= bad
    assert client.post("/v1/recommendations", json=b).status_code == 422


# ---------------------------------------------------------------- behaviour


def test_cold_start_from_onboarding_preferences(client):
    r = client.post("/v1/recommendations", json=body(cuisines=["Japanese"], price_levels=[3]))
    got = ids(r)
    assert len(got) == 5 and all(int(b[1:]) >= 10 for b in got)


def test_interactions_drive_collaborative_signal(client):
    r = client.post("/v1/recommendations", json=body(interactions=[ev("b1"), ev("b2"), ev("b3")]))
    assert all(int(b[1:]) < 10 for b in ids(r))


def test_excluded_dismissed_and_closed_are_never_returned(client):
    b = body(cuisines=["Pizza"], interactions=[ev("b4", "DISMISS", -5)])
    b["exclude_business_ids"] = ["b0", "b1"]
    b["k"] = 50
    got = set(ids(client.post("/v1/recommendations", json=b)))
    assert not got & {"b0", "b1", "b4", CLOSED}


def test_empty_profile_returns_popular(client):
    r = client.post("/v1/recommendations", json=body())
    assert r.status_code == 200 and len(ids(r)) == 5


def test_no_duplicates_and_sorted(client):
    data = client.post("/v1/recommendations", json=body(cuisines=["Pizza"]) | {"k": 30}).json()
    got = [i["business_id"] for i in data["items"]]
    scores = [i["score"] for i in data["items"]]
    assert len(got) == len(set(got)) and scores == sorted(scores, reverse=True)


def test_v1_similar(client):
    r = client.get("/v1/restaurants/b2/similar", params={"k": 4})
    assert r.status_code == 200
    assert "b2" not in ids(r) and len(ids(r)) == 4
    assert client.get("/v1/restaurants/unknown/similar").status_code == 404


# ---------------------------------------------------------------- decay maths


def _i(bid, type_, w, days):
    return MlInteraction(
        business_id=bid, type=type_, weight=w, timestamp=NOW - timedelta(days=days)
    )


def test_recency_decay_halves_each_half_life():
    pos, _ = decayed_weights([_i("a", "SAVE", 4.0, HALF_LIFE_DAYS)], now=NOW)
    assert pos["a"] == pytest.approx(2.0)


def test_unsave_cancels_save_and_dismiss_removes():
    pos, dismissed = decayed_weights(
        [
            _i("a", "SAVE", 3, 0),
            _i("a", "UNSAVE", -3, 0),
            _i("b", "CLICK", 1, 0),
            _i("b", "DISMISS", -5, 0),
        ],
        now=NOW,
    )
    assert pos == {} and dismissed == {"b"}


def test_future_timestamp_is_not_amplified():
    pos, _ = decayed_weights([_i("a", "SAVE", 2.0, -10)], now=NOW)
    assert pos["a"] == pytest.approx(2.0)
