import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.pipeline.retrain import retrain
from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.model_registry.bundle import build_bundle, latest_version, load_bundle
from hungrezy_ml.service.services.engine import RecommendationEngine
from recsys_helpers import clustered_matrix
from test_service import synthetic_data

# ---------------------------------------------------------------- metrics


@pytest.fixture(scope="module")
def engine():
    inter, rest = synthetic_data()
    return RecommendationEngine(build_bundle(inter, rest, version="vmetrics", als_factors=4))


def test_metrics_endpoint_counts_requests_by_route_template(engine):
    with TestClient(create_app(engine=engine)) as c:
        c.get("/restaurants/b1/similar")
        c.get("/restaurants/b2/similar")
        c.get("/users/u0/recommendations", params={"k": 3})
        body = c.get("/metrics").text
    assert 'hungrezy_model_info{version="vmetrics"} 1.0' in body
    assert "hungrezy_model_loaded 1.0" in body
    # One series for the template, not one per restaurant id (bounded cardinality).
    assert 'route="/restaurants/{business_id}/similar",status="200"} 2.0' in body
    assert "b1" not in body
    assert 'hungrezy_recommendations_served_total{strategy="personalized"} 3.0' in body
    assert "hungrezy_http_request_duration_seconds_bucket" in body


def test_metrics_without_model(tmp_path):
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert "hungrezy_model_loaded 0.0" in c.get("/metrics").text


def test_separate_apps_do_not_share_registries(engine):
    with TestClient(create_app(engine=engine)) as a, TestClient(create_app(engine=engine)) as b:
        a.get("/health")
        assert 'route="/health"' not in b.get("/metrics").text


# ---------------------------------------------------------------- retraining gate


def _world(tmp_path, n_copies=3):
    """Clustered synthetic interactions spread over time, replicated to get enough users."""
    rows = []
    rng = np.random.default_rng(0)
    for copy in range(n_copies):
        coo = clustered_matrix(seed=copy).tocoo()
        for u, i, r in zip(coo.row, coo.col, coo.data, strict=True):
            rows.append((f"u{copy}_{u}", f"b{i}", int(r)))
    inter = pd.DataFrame(rows, columns=["user_id", "business_id", "rating"])
    inter["rating"] = inter["rating"].astype("int8")
    inter["first_ts"] = pd.Timestamp("2018-01-01") + pd.to_timedelta(
        rng.permutation(len(inter)), unit="h"
    )
    inter["last_ts"] = inter["first_ts"]
    inter["n_reviews"] = np.int32(1)
    _, rest = synthetic_data()
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    paths.ensure()
    inter.to_parquet(paths.data_processed / "interactions.parquet")
    rest.to_parquet(paths.data_processed / "restaurants.parquet")
    return paths


SMALL = {"factors": [2, 4], "reg": [0.1], "alpha": [5.0]}


def test_first_run_promotes_and_records_decision(tmp_path):
    paths = _world(tmp_path)
    d = retrain(paths, k=5, grid=SMALL, iterations=5, min_eval_users=5, min_user=1, min_item=1)
    assert d["promoted"] and d["champion"] is None
    v = latest_version(paths.models)
    assert v.name == d["new_version"]
    b = load_bundle(v)
    assert b.params["als_reg"] == 0.1
    assert "offline_test" in b.metrics
    assert len(list((paths.reports / "retrain").glob("*.json"))) == 1


def test_second_run_compares_on_the_same_split(tmp_path):
    paths = _world(tmp_path)
    kw = dict(k=5, grid=SMALL, iterations=5, min_eval_users=5, min_user=1, min_item=1)
    retrain(paths, **kw)
    d = retrain(paths, tolerance=0.0, **kw)
    assert d["champion"] is not None
    # Same data, same split, deterministic seeds: the challenger at least ties the champion.
    assert d["challenger"]["test"]["ndcg@5"] >= d["champion"]["test"]["ndcg@5"] - 1e-12


def test_sanity_gate_blocks_promotion(tmp_path):
    paths = _world(tmp_path)
    d = retrain(paths, k=5, grid=SMALL, iterations=5, min_eval_users=10_000, min_user=1, min_item=1)
    assert not d["promoted"]
    assert any("evaluation users" in p for p in d["sanity_problems"])
    assert not paths.models.exists() or not any(paths.models.iterdir())
    saved = json.loads(next((paths.reports / "retrain").glob("*.json")).read_text())
    assert saved["promoted"] is False


def _add_signals(paths, n_tips=200):
    inter = pd.read_parquet(paths.data_processed / "interactions.parquet")
    rng = np.random.default_rng(1)
    pick = inter.sample(n_tips, random_state=1)
    tips = pd.DataFrame(
        {
            "user_id": pick["user_id"].to_numpy(),
            "business_id": pick["business_id"].to_numpy(),
            "event_type": pd.Categorical(["tip"] * n_tips, categories=["tip"]),
            "event_ts": (pick["first_ts"] - pd.Timedelta(minutes=1)).astype("datetime64[ms]"),
            "source": pd.Categorical(["yelp"] * n_tips, categories=["yelp", "app"]),
        }
    )
    tips.to_parquet(paths.data_processed / "implicit_events.parquet")
    ck = pd.DataFrame(
        {
            "business_id": rng.choice(inter["business_id"].unique(), 300),
            "checkin_ts": pd.Timestamp("2018-01-01")
            + pd.to_timedelta(rng.integers(0, 2000, 300), unit="h"),
        }
    ).drop_duplicates()
    ck["checkin_ts"] = ck["checkin_ts"].astype("datetime64[ms]")
    ck.to_parquet(paths.data_processed / "checkins.parquet")


def test_retrain_compares_ratings_against_all_signals(tmp_path):
    paths = _world(tmp_path)
    _add_signals(paths)
    d = retrain(paths, k=5, grid=SMALL, iterations=5, min_eval_users=5, min_user=1, min_item=1)
    inputs = {row["input"] for row in d["validation_grid"]}
    assert inputs == {"ratings", "signals"}
    assert d["signals_available"]["tip"] > 0
    assert d["challenger"]["config"]["input"] in inputs
    b = load_bundle(latest_version(paths.models))
    assert b.checkins is not None and b.checkins.n_checkins > 0
    assert (b.params["signals"] is not None) == (d["challenger"]["config"]["input"] == "signals")


def test_retrain_without_extra_signals_only_tries_ratings(tmp_path):
    paths = _world(tmp_path)
    d = retrain(paths, k=5, grid=SMALL, iterations=5, min_eval_users=5, min_user=1, min_item=1)
    assert {row["input"] for row in d["validation_grid"]} == {"ratings"}
    assert load_bundle(latest_version(paths.models)).checkins is None
