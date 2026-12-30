"""The inference service: endpoints, validation, model registry, cache, auth, rate limiting,
timeouts, error shape and logging."""

import json
import logging
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.core.config import Settings
from hungrezy_ml.service.core.logging import JsonFormatter
from hungrezy_ml.service.core.rate_limit import TokenBucketLimiter
from hungrezy_ml.service.model_registry.bundle import build_bundle, save_bundle
from hungrezy_ml.service.model_registry.registry import ModelRegistry, check_metadata
from hungrezy_ml.service.model_registry.validation import BundleValidationError, check_bundle
from hungrezy_ml.service.services.cache import MemoryCache, RedisCache, ResponseCache
from hungrezy_ml.service.services.engine import RecommendationEngine
from test_service import CLOSED, synthetic_data

TOKEN = "s3cret-token-for-tests"


@pytest.fixture(scope="module")
def bundle():
    inter, rest = synthetic_data()
    return build_bundle(
        inter, rest, version="vapi", als_factors=4, als_iterations=10, semantic_dim=None
    )


@pytest.fixture(scope="module")
def engine(bundle):
    return RecommendationEngine(bundle)


def settings(**kw):
    base = {"env": "test", "warmup": False, "log_json": True}
    return Settings(**(base | kw))


@pytest.fixture(scope="module")
def client(engine):
    with TestClient(create_app(engine=engine, settings=settings())) as c:
        yield c


def num(rid: str) -> int:
    return int(rid[1:])


def post(client, path, **body):
    return client.post(f"/recommendations/{path}", json=body)


# ------------------------------------------------------------------ endpoints


def test_personalized_known_user(client):
    r = post(client, "personalized", user_id="u2", k=5)
    assert r.status_code == 200
    j = r.json()
    assert j["model_version"] == "vapi" and j["mode"] == "personalized"
    assert j["strategy"] == "personalized"
    ranks = [i["rank"] for i in j["items"]]
    assert ranks == list(range(1, len(ranks) + 1)) and len(ranks) == 5
    scores = [i["score"] for i in j["items"]]
    assert scores == sorted(scores, reverse=True)
    assert sum(num(i["restaurant_id"]) < 10 for i in j["items"]) >= 3  # pizza-cluster user
    for i in j["items"]:
        assert i["source"] in i["nominated_by"]
        f = i["features"]
        assert all(v is None or 0 <= v <= 1 for k, v in f.items() if k != "distance_km")
    assert "weights" not in json.dumps(j)  # internal weights are never exposed


def test_every_mode_and_cold_start(client):
    onboarding = post(client, "personalized", user_id="new-1", k=5, cuisines=["Sushi Bars"]).json()
    assert onboarding["strategy"] == "new_user_onboarding"
    assert all(num(i["restaurant_id"]) >= 10 for i in onboarding["items"])
    cold = post(client, "personalized", user_id="new-2", k=5).json()
    assert cold["strategy"] == "new_user_popularity" and len(cold["items"]) == 5
    sparse = post(
        client, "hybrid", user_id="app-3", k=5, interactions=[{"restaurant_id": "b11", "weight": 1}]
    ).json()
    assert sparse["strategy"] == "sparse_user"
    assert "b11" not in [i["restaurant_id"] for i in sparse["items"]]  # visited: not shown
    content = post(client, "content", user_id="app-4", k=3, cuisines=["Pizza"]).json()
    assert content["items"] and all(i["source"] == "content" for i in content["items"])
    collab = post(client, "collaborative", user_id="u12", k=3).json()
    assert collab["items"] and {i["source"] for i in collab["items"]} <= {
        "collaborative",
        "matrix_factorization",
    }


def test_single_source_modes_say_when_they_cannot_score(client):
    for mode in ("content", "collaborative"):
        j = post(client, mode, user_id="nobody", k=3).json()
        assert j["strategy"] == "unavailable" and j["items"] == []


def test_new_restaurant_is_reachable_through_metadata(client):
    j = post(client, "content", user_id="app-5", k=11, cuisines=["Sushi Bars"]).json()
    assert "b20" in [i["restaurant_id"] for i in j["items"]]  # no interactions at all
    b20 = next(i for i in j["items"] if i["restaurant_id"] == "b20")
    assert b20["features"]["matrix_factorization"] is None  # MF cannot score it


def test_hard_filters(client):
    j = post(
        client,
        "hybrid",
        user_id="u2",
        k=20,
        include_closed=False,
        exclude_restaurant_ids=["b1", "b2"],
        location={"latitude": 39.95, "longitude": -75.16},
        radius_km=50,
        price_range={"min": 1, "max": 4},
    ).json()
    ids = [i["restaurant_id"] for i in j["items"]]
    assert ids and CLOSED not in ids and not {"b1", "b2"} & set(ids)
    assert all(num(b) < 10 for b in ids)  # Tampa is outside 50 km
    assert all(i["features"]["distance_km"] <= 50 for i in j["items"])
    assert len(ids) == len(set(ids))
    nothing = post(
        client,
        "hybrid",
        user_id="u2",
        k=5,
        price_range={"min": 4, "max": 4},
        location={"latitude": 0, "longitude": 0},
        radius_km=1,
    ).json()
    assert nothing["items"] == [] and nothing["strategy"] == "personalized"  # empty, honestly


def test_similar_and_explain(client):
    j = post(client, "similar", restaurant_id="b1", k=4, exclude_restaurant_ids=["b2"]).json()
    ids = [i["restaurant_id"] for i in j["items"]]
    assert len(ids) == 4 and "b1" not in ids and "b2" not in ids
    assert all(num(b) < 10 for b in ids)
    e = post(client, "explain", user_id="u2", restaurant_id="b3").json()
    assert e["restaurant_id"] == "b3" and e["eligible"] is True and e["reasons"]
    assert e["features"]["content"] is not None
    closed = post(client, "explain", user_id="u2", restaurant_id=CLOSED).json()
    assert closed["eligible"] is False
    assert post(client, "explain", user_id="u2", restaurant_id="b999").status_code == 404
    assert post(client, "similar", restaurant_id="nope").status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {},  # missing user_id
        {"user_id": ""},
        {"user_id": "a b"},
        {"user_id": "<script>"},
        {"user_id": "u", "k": 0},
        {"user_id": "u", "k": 101},
        {"user_id": "u", "location": {"latitude": 91, "longitude": 0}},
        {"user_id": "u", "location": {"latitude": 1}},
        {"user_id": "u", "radius_km": 5},
        {"user_id": "u", "location": {"latitude": 1, "longitude": 1}, "radius_km": 0},
        {"user_id": "u", "price_range": {"min": 3, "max": 2}},
        {"user_id": "u", "price_range": {"min": 0}},
        {"user_id": "u", "cuisines": ["x" * 65]},
        {"user_id": "u", "cuisines": ["c"] * 21},
        {"user_id": "u", "exclude_restaurant_ids": ["../etc"]},
        {"user_id": "u", "hour": 24},
        {"user_id": "u", "diversity": 1.5},
        {"user_id": "u", "unknown_field": 1},
    ],
)
def test_validation_rejects_bad_requests(client, body):
    r = client.post("/recommendations/personalized", json=body)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "invalid_request" and err["request_id"]
    assert "<script>" not in r.text  # input values are not echoed back


def test_malformed_json_is_a_422(client):
    r = client.post(
        "/recommendations/personalized",
        content=b"{not json",
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422


def test_models_status_and_safe_metadata(client):
    s = client.get("/models/status").json()
    assert s["loaded"] and s["model_version"] == "vapi"
    assert set(s["sources"]) == {
        "content",
        "collaborative",
        "matrix_factorization",
        "popularity",
        "geographic",
    }
    assert s["cache"]["backend"] == "memory"
    meta = client.get("/model").json()
    assert meta["n_items"] == 21 and "weights" not in meta and "params" not in meta


# ------------------------------------------------------------------ cache


def test_cache_hits_and_invalidation(engine):
    with TestClient(create_app(engine=engine, settings=settings())) as c:
        body = {"user_id": "cache-user", "k": 3, "cuisines": ["Pizza"]}
        first = post(c, "personalized", **body).json()
        second = post(c, "personalized", **body).json()
        assert not first["cached"] and second["cached"]
        assert first["items"] == second["items"]
        other = post(c, "personalized", **(body | {"hour": 9})).json()
        assert not other["cached"]  # different context, different entry
        c.put("/users/cache-user/preferences", json={"cuisines": ["Sushi Bars"]})
        assert not post(c, "personalized", **body).json()["cached"]  # invalidated
        status = c.get("/models/status").json()["cache"]
        assert status["hits"] == 1 and status["hit_rate"] == pytest.approx(1 / 4)


def test_memory_cache_ttl_and_lru():
    now = [0.0]
    m = MemoryCache(max_entries=2, clock=lambda: now[0])
    m.set("a", b"1", ttl=10)
    m.set("b", b"2", ttl=10)
    assert m.get("a") == b"1"  # a is now most recent
    m.set("c", b"3", ttl=10)
    assert m.get("b") is None and m.get("a") == b"1"  # b evicted
    now[0] = 11
    assert m.get("a") is None  # expired
    m.set("v1:x:uabc:1", b"x", 10)
    assert m.delete_matching(":uabc:") == 1


class FakeRedis:
    def __init__(self, fail=False):
        self.data, self.fail = {}, fail

    def _check(self):
        if self.fail:
            raise ConnectionError("redis down")

    def get(self, k):
        self._check()
        return self.data.get(k)

    def set(self, k, v, px):
        self._check()
        self.data[k] = v

    def scan_iter(self, match, count):
        import fnmatch

        self._check()
        return [k for k in self.data if fnmatch.fnmatch(k, match)]

    def delete(self, *keys):
        for k in keys:
            self.data.pop(k, None)
        return len(keys)


def test_redis_cache_and_outage_degrades_to_a_miss():
    from hungrezy_ml.service.monitoring.metrics import ServiceMetrics

    m = ServiceMetrics()
    rc = ResponseCache(RedisCache(FakeRedis()), ttl=30, metrics=m)
    key = rc.key("v1", "personalized", "user-9", {"k": 3})
    assert "user-9" not in key  # raw user ids never reach Redis
    rc.set(key, {"a": 1})
    assert rc.get(key) == {"a": 1}
    rc.invalidate_user("user-9")
    assert rc.get(key) is None
    down = ResponseCache(RedisCache(FakeRedis(fail=True)), ttl=30, metrics=m)
    down.set(key, {"a": 1})  # no exception
    assert down.get(key) is None
    assert m.cache_counts() == {"hit": 1, "miss": 1, "error": 2}


def test_service_keeps_serving_when_the_cache_store_is_down(engine):
    app = create_app(engine=engine, settings=settings())
    with TestClient(app) as c:
        app.state.cache.backend = RedisCache(FakeRedis(fail=True))
        r = post(c, "personalized", user_id="u2", k=3)
        assert r.status_code == 200 and len(r.json()["items"]) == 3
        assert c.get("/models/status").json()["cache"]["errors"] >= 1


# ------------------------------------------------------------------ security and limits


def test_auth_required_when_token_configured(engine):
    with TestClient(create_app(engine=engine, settings=settings(service_token=TOKEN))) as c:
        assert c.get("/health").status_code == 200  # probes stay open
        assert c.get("/ready").status_code == 200
        r = post(c, "personalized", user_id="u2")
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
        assert r.headers["www-authenticate"] == "Bearer"
        bad = c.post(
            "/recommendations/personalized",
            json={"user_id": "u2"},
            headers={"Authorization": "Bearer wrong-token-xxxxxxxx"},
        )
        assert bad.status_code == 401
        ok = c.post(
            "/recommendations/personalized",
            json={"user_id": "u2"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert ok.status_code == 200
        alt = c.get("/models/status", headers={"X-Service-Token": TOKEN})
        assert alt.status_code == 200


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(env="production")  # production needs a token
    with pytest.raises(ValueError):
        Settings(service_token="short")
    with pytest.raises(ValueError):
        Settings.from_env({"HUNGREZY_REQUEST_TIMEOUT_S": "abc"})
    s = Settings.from_env({"HUNGREZY_ENV": "production", "HUNGREZY_SERVICE_TOKEN": TOKEN})
    assert s.rate_limit_per_min == 600 and s.auth_enabled
    assert TOKEN not in repr(s)  # secrets stay out of logs
    assert Settings.from_env({}).rate_limit_per_min == 0
    # constructing Settings directly follows the same environment rule
    assert Settings(env="test").rate_limit_per_min == 0
    assert Settings(env="production", service_token=TOKEN).rate_limit_per_min == 600


def test_token_bucket():
    now = [0.0]
    lim = TokenBucketLimiter(per_minute=60, burst=2, clock=lambda: now[0])
    assert lim.acquire("a") == 0 and lim.acquire("a") == 0
    wait = lim.acquire("a")
    assert wait == pytest.approx(1.0)  # 1 token per second
    assert lim.acquire("b") == 0  # callers are independent
    now[0] = 1.0
    assert lim.acquire("a") == 0
    assert TokenBucketLimiter(0, 1).acquire("x") == 0  # disabled


def test_rate_limit_answers_429_with_retry_after(engine):
    s = settings(rate_limit_per_min=60, rate_limit_burst=2)
    with TestClient(create_app(engine=engine, settings=s)) as c:
        codes = [post(c, "personalized", user_id="u2", k=1).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = post(c, "personalized", user_id="u2", k=1)
        assert int(r.headers["retry-after"]) >= 1
        assert c.get("/health").status_code == 200  # never limited


def test_request_timeout_returns_504(engine):
    app = create_app(engine=engine, settings=settings(request_timeout_s=0.05))
    with TestClient(app) as c:
        slow = app.state.pipeline.recommend

        def sleepy(*a, **kw):
            time.sleep(0.3)
            return slow(*a, **kw)

        app.state.pipeline.recommend = sleepy
        r = post(c, "personalized", user_id="u2", k=1)
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
        app.state.pipeline.recommend = slow


def test_unexpected_errors_are_generic_500s(engine):
    app = create_app(engine=engine, settings=settings())
    with TestClient(app, raise_server_exceptions=False) as c:

        def boom(*a, **kw):
            raise RuntimeError("secret internal detail /srv/models")

        app.state.pipeline.recommend = boom
        r = post(c, "personalized", user_id="u2")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "internal_error"
        assert "secret" not in r.text and r.headers["x-request-id"]


def test_request_id_is_propagated_or_generated(client):
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"
    r = client.get("/health", headers={"X-Request-ID": "bad id\n"})
    assert r.headers["x-request-id"] != "bad id\n" and len(r.headers["x-request-id"]) == 32


def test_access_log_has_no_personal_data(engine, caplog):
    with TestClient(create_app(engine=engine, settings=settings())) as c:
        logger = logging.getLogger("hungrezy.service.access")
        logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger="hungrezy.service.access"):
                post(
                    c,
                    "personalized",
                    user_id="private-user-77",
                    k=2,
                    cuisines=["Pizza"],
                    location={"latitude": 39.9, "longitude": -75.1},
                )
        finally:
            logger.removeHandler(caplog.handler)
    lines = [JsonFormatter().format(r) for r in caplog.records]
    assert lines
    text = "\n".join(lines)
    assert "private-user-77" not in text and "39.9" not in text
    rec = json.loads(lines[-1])
    assert rec["route"] == "/recommendations/personalized" and rec["status"] == 200
    assert {"request_id", "duration_ms", "model_version"} <= set(rec)


def test_json_formatter_redacts_sensitive_extras():
    rec = logging.makeLogRecord({"msg": "x", "user_id": "u1", "token": "t", "route": "/a"})
    out = json.loads(JsonFormatter().format(rec))
    assert out["user_id"] == "[redacted]" and out["token"] == "[redacted]"
    assert out["route"] == "/a"


# ------------------------------------------------------------------ model registry


def test_registry_picks_newest_good_version_and_falls_back(tmp_path, bundle):
    import copy

    good = copy.copy(bundle)
    good.version = "v2025a"
    save_bundle(good, tmp_path)
    newer = copy.copy(bundle)
    newer.version = "v2026b"
    out = save_bundle(newer, tmp_path)
    (out / "bundle.joblib").write_bytes(b"corrupted")  # broken newest build
    res = ModelRegistry(tmp_path).load()
    assert res.bundle.version == "v2025a"
    assert [r.version for r in res.rejected] == ["v2026b"]
    assert "sha256" in res.rejected[0].reason
    pinned = ModelRegistry(tmp_path, pinned="v2026b").load()
    assert pinned.bundle is None  # a broken pin is not overridden
    assert ModelRegistry(tmp_path, pinned="v0").load().rejected[0].reason == (
        "pinned version not found"
    )
    assert ModelRegistry(tmp_path / "missing").load().bundle is None


def test_metadata_compatibility_rules():
    assert check_metadata({"bundle_format": 99})[0].startswith("bundle_format 99")
    assert "newer" in check_metadata({"package_version": "99.0.0"})[0]
    from hungrezy_ml.service.model_registry.registry import _major

    assert _major("10.0.0") > _major("9.9.9")  # numeric, not text, comparison
    assert _major("1.0.0rc1") == 1
    reason, _ = check_metadata({"library_versions": {"numpy": "1.0.0"}})
    assert "major version" in reason
    from hungrezy_ml.service.model_registry.bundle import library_versions

    v = library_versions()["numpy"]
    major, minor = v.split(".")[:2]
    reason, warnings = check_metadata({"library_versions": {"numpy": f"{major}.{minor}.999"}})
    assert reason is None and warnings
    assert check_metadata({}) == (None, [])  # format-1 bundles without the new fields


def test_bundle_data_validation(bundle):
    import copy

    assert check_bundle(bundle) == []
    bad = copy.deepcopy(bundle)
    bad.als.item_factors_[0, 0] = np.nan
    bad.items.loc[1, "business_id"] = bad.items.loc[0, "business_id"]
    bad.items.loc[2, "stars"] = 7.0
    problems = check_bundle(bad)
    assert any("ALS item factors" in p for p in problems)
    assert any("duplicate business_id" in p for p in problems)
    assert any("stars outside" in p for p in problems)
    with pytest.raises(BundleValidationError):
        from hungrezy_ml.service.model_registry.validation import validate_bundle

        validate_bundle(bad)


def test_app_without_a_model_answers_503(tmp_path):
    with TestClient(create_app(model_dir=tmp_path, settings=settings())) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").json() == {"ready": False, "model_version": None}
        r = post(c, "personalized", user_id="u1")
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
        assert c.get("/models/status").json()["loaded"] is False


def test_reload_swaps_in_a_new_version_and_clears_the_cache(tmp_path, bundle):
    import copy

    b1 = copy.copy(bundle)
    b1.version = "v1"
    save_bundle(b1, tmp_path)
    app = create_app(model_dir=tmp_path, settings=settings(warmup=True))
    with TestClient(app) as c:
        assert c.get("/ready").json()["model_version"] == "v1"
        st = c.get("/models/status").json()
        assert st["warmup_seconds"] is not None and st["load_seconds"] is not None
        post(c, "personalized", user_id="u2", k=2)
        b2 = copy.copy(bundle)
        b2.version = "v2"
        save_bundle(b2, tmp_path)
        assert c.post("/models/reload").json()["model_version"] == "v2"
        assert not post(c, "personalized", user_id="u2", k=2).json()["cached"]
        assert post(c, "personalized", user_id="u2", k=2).json()["model_version"] == "v2"


def test_old_bundle_class_path_still_unpickles():
    """Bundles saved before the package split stored `hungrezy_ml.service.bundle.ModelBundle`."""
    import pickle

    from hungrezy_ml.service import bundle as legacy
    from hungrezy_ml.service.model_registry.bundle import ModelBundle

    assert legacy.ModelBundle is ModelBundle
    old = pickle.dumps(ModelBundle, protocol=0).replace(  # text opcodes: no length prefixes
        b"hungrezy_ml.service.model_registry.bundle", b"hungrezy_ml.service.bundle"
    )
    assert pickle.loads(old) is ModelBundle
