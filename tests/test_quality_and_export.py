import json

import numpy as np
import pandas as pd

from conftest import make_business, make_review, make_tip, make_user, write_jsonl
from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.data.export import CATALOG_FIELDS, catalog_records, export_catalog
from hungrezy_ml.data.ingest import convert_entity
from hungrezy_ml.data.pipeline import load_processed, run_pipeline
from hungrezy_ml.data.quality import dataset_statistics, profile_column, profile_table
from hungrezy_ml.data.yelp_schema import get_spec

# ---------------------------------------------------------------- profiling


def test_profile_column_numeric_with_nulls():
    p = profile_column(pd.Series([1.0, np.nan, 3.0, 3.0]))
    assert p["null_count"] == 1
    assert p["null_fraction"] == 0.25
    assert (p["n_unique"], p["min"], p["max"]) == (2, 1.0, 3.0)


def test_profile_column_lists_report_lengths_not_values():
    p = profile_column(pd.Series([["a", "b"], [], ["c"]]))
    assert "n_unique" not in p
    assert (p["length_min"], p["length_max"]) == (0, 2)
    assert p["empty_fraction"] == round(1 / 3, 6)


def test_profile_table_is_json_serialisable():
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2020-01-01", None]).astype("datetime64[ms]"),
            "s": ["x", None],
            "i": pd.array([1, None], dtype="Int32"),
        }
    )
    json.dumps(profile_table(df))


def test_dataset_statistics_density_and_overlap():
    inter = pd.DataFrame(
        {
            "user_id": ["u0", "u0", "u1"],
            "business_id": ["b0", "b1", "b0"],
            "rating": pd.Series([5, 3, 4], dtype="int8"),
            "first_ts": pd.to_datetime(["2019-01-01"] * 3),
            "last_ts": pd.to_datetime(["2019-02-01"] * 3),
            "n_reviews": pd.Series([1, 2, 1], dtype="int32"),
        }
    )
    events = pd.DataFrame(
        {
            "user_id": ["u0", "u2"],
            "business_id": ["b0", "b1"],
            "event_type": pd.Categorical(["tip", "tip"]),
        }
    )
    restaurants = pd.DataFrame(
        {"business_id": ["b0", "b1", "b2"], "is_open": [1, 0, 1], "city": ["A", "A", "B"]}
    )
    s = dataset_statistics(
        {"interactions": inter, "restaurants": restaurants, "implicit_events": events}
    )
    # 3 observed cells out of 2 users x 2 items.
    assert s["explicit"]["density"] == 0.75
    assert s["explicit"]["rating_distribution"] == {"3": 1, "4": 1, "5": 1}
    assert s["explicit"]["repeat_review_pairs"] == 1
    assert s["catalog"]["restaurants_without_explicit_feedback"] == 1
    # (u0, b0) is also rated; (u2, b1) is implicit-only, from a user with no rating.
    assert s["implicit"]["pairs_without_rating"] == 1
    assert s["implicit"]["users_without_rating"] == 1


# ---------------------------------------------------------------- catalog export


def test_catalog_records_are_json_safe():
    restaurants = pd.DataFrame(
        {
            "business_id": ["b0"],
            "name": ["Place"],
            "address": [None],
            "city": ["Philadelphia"],
            "state": ["PA"],
            "postal_code": ["19107"],
            "latitude": [39.95],
            "longitude": [-75.16],
            "categories": [["Restaurants", "Thai"]],
            "cuisines": [["Thai"]],
            "price_range": pd.array([pd.NA], dtype="Float32"),
            "is_open": pd.Series([1], dtype="int8"),
            "stars": pd.Series([4.5], dtype="float32"),
            "review_count": pd.Series([10], dtype="int32"),
            "hours": ['{"Monday": "11:0-22:0"}'],
            "delivery": [True],
            "wifi": [None],
        }
    )
    [rec] = catalog_records(restaurants)
    assert set(CATALOG_FIELDS) <= set(rec)
    assert rec["price_range"] is None
    assert rec["is_open"] is True
    assert rec["hours"] == {"Monday": "11:0-22:0"}
    assert rec["attributes"] == {"delivery": True, "wifi": None}
    json.dumps(rec, allow_nan=False)  # raises on NaN


def test_export_catalog_writes_one_line_per_restaurant(tmp_path):
    restaurants = pd.DataFrame(
        {
            "business_id": ["b0", "b1"],
            "name": ["A", "B"],
            "city": ["X", "X"],
            "state": ["PA", "PA"],
            "latitude": [1.0, 2.0],
            "longitude": [3.0, 4.0],
            "categories": [[], []],
            "cuisines": [[], []],
            "is_open": [1, 0],
            "stars": [4.0, 3.0],
            "review_count": [1, 2],
        }
    )
    path = tmp_path / "catalog.jsonl"
    assert export_catalog(restaurants, path) == 2
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["business_id"] for line in lines] == ["b0", "b1"]


# ---------------------------------------------------------------- full pipeline, all five files


def test_pipeline_with_all_five_sources(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / get_spec("business").filename, [make_business(i) for i in range(5)])
    write_jsonl(raw / get_spec("review").filename, [make_review(i) for i in range(40)])
    write_jsonl(raw / get_spec("user").filename, [make_user(i) for i in range(7)])
    # Tips from u0..u7 on b0..b7: only b0..b4 are restaurants; u7 has no review.
    tips = [make_tip(i) for i in range(8)]
    write_jsonl(raw / get_spec("tip").filename, tips)
    checkins = [
        {"business_id": "b0", "date": "2016-04-26 19:49:16, 2016-08-30 18:36:57"},
        {"business_id": "b1", "date": "2016-04-26 19:49:16, junk"},
        {"business_id": "b9", "date": "2016-04-26 19:49:16"},
    ]
    write_jsonl(raw / get_spec("checkin").filename, checkins)
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    for e in ("business", "review", "user", "tip", "checkin"):
        convert_entity(e, raw, paths.data_interim)

    report = run_pipeline(paths)

    assert report["missing_sources"] == []
    assert report["rows"]["tips"] == 5  # tips on b0..b4
    assert report["rows"]["checkins"] == 3  # b0 x2, b1 x1 (junk and b9 dropped)
    events = load_processed("implicit_events", paths=paths)
    assert len(events) == 5
    users = load_processed("users", paths=paths)
    # Users come from reviews (u0..u6) and tips; keys are 0..n-1 in user_id order.
    assert users["user_id"].is_monotonic_increasing
    assert users["user_key"].tolist() == list(range(len(users)))
    restaurants = load_processed("restaurants", paths=paths)
    assert restaurants["restaurant_key"].tolist() == list(range(5))

    out = paths.data_processed
    quality = json.loads((out / "quality_report.json").read_text(encoding="utf-8"))
    assert quality["statistics"]["checkins"]["n_events"] == 3
    assert set(quality["tables"]) == {
        "restaurants",
        "users",
        "reviews",
        "interactions",
        "tips",
        "implicit_events",
        "checkins",
    }
    assert "# HUNGREZY data quality report" in (out / "quality_report.md").read_text(
        encoding="utf-8"
    )
    catalog = (out / "restaurants_catalog.jsonl").read_text(encoding="utf-8").splitlines()
    assert sorted(json.loads(line)["business_id"] for line in catalog) == [
        f"b{i}" for i in range(5)
    ]
    cleaning = {c["table"]: c for c in report["cleaning"]}
    assert cleaning["checkins"]["dropped"]["unparseable_timestamp"] == 1


def test_pipeline_is_reproducible(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / get_spec("business").filename, [make_business(i) for i in range(5)])
    write_jsonl(raw / get_spec("review").filename, [make_review(i) for i in range(40)])
    write_jsonl(raw / get_spec("user").filename, [make_user(i) for i in range(7)])
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    for e in ("business", "review", "user"):
        convert_entity(e, raw, paths.data_interim)

    run_pipeline(paths)
    first = {t: load_processed(t, paths=paths) for t in ("restaurants", "users", "interactions")}
    run_pipeline(paths)
    for t, df in first.items():
        pd.testing.assert_frame_equal(df, load_processed(t, paths=paths))
