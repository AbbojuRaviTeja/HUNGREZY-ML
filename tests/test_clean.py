import json

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from conftest import make_business, make_review, make_user, write_jsonl
from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.data.clean import (
    build_interactions,
    clean_businesses,
    clean_reviews,
    clean_users,
    extract_attributes,
    parse_attr_value,
    parse_categories,
)
from hungrezy_ml.data.filters import IdEncoder, k_core
from hungrezy_ml.data.implicit import assign_keys
from hungrezy_ml.data.ingest import convert_entity
from hungrezy_ml.data.pipeline import load_processed, run_pipeline
from hungrezy_ml.data.validation import referential_integrity, validate
from hungrezy_ml.data.yelp_schema import ENTITIES, get_spec

# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("True", True),
        ("False", False),
        ("u'free'", "free"),
        ("'none'", None),
        ("None", None),
        ("2", 2),
        ("{'garage': False}", {"garage": False}),
        ("u'very_loud'", "very_loud"),
        ("__import__('os')", "__import__('os')"),  # never executed
        (None, None),
    ],
)
def test_parse_attr_value(raw, expected):
    assert parse_attr_value(raw) == expected


def test_parse_categories_strips_and_dedupes():
    assert parse_categories(" Pizza, Restaurants,Pizza ,, Bars") == ["Pizza", "Restaurants", "Bars"]
    assert parse_categories(None) == []


def test_extract_attributes():
    a = extract_attributes(
        json.dumps(
            {
                "RestaurantsPriceRange2": "3",
                "RestaurantsDelivery": "True",
                "WiFi": "u'free'",
                "OutdoorSeating": "None",
            }
        )
    )
    assert a["price_range"] == 3
    assert a["delivery"] is True
    assert a["wifi"] == "free"
    assert a["outdoor_seating"] is None


@pytest.mark.parametrize(
    "bad", [None, "", "not json", "[1,2]", json.dumps({"RestaurantsPriceRange2": "9"})]
)
def test_extract_attributes_bad_input_gives_missing(bad):
    assert np.isnan(extract_attributes(bad)["price_range"])


# ---------------------------------------------------------------- businesses


def _biz_df(rows):
    df = pd.DataFrame(rows)
    df["attributes"] = df["attributes"].map(lambda a: json.dumps(a) if a is not None else None)
    df["hours"] = df["hours"].map(json.dumps)
    return df.astype({"review_count": "int32", "stars": "float32", "is_open": "int8"})


def test_clean_businesses_rules_are_counted():
    rows = [make_business(i) for i in range(8)]
    rows[1]["categories"] = "Hair Salons"
    rows[2]["latitude"] = None
    rows[3]["latitude"], rows[3]["longitude"] = 0.0, 0.0
    rows[4]["stars"] = 4.2
    rows[5] = dict(rows[0])  # duplicate id
    out, rep = clean_businesses(_biz_df(rows))
    assert rep.dropped["not_a_restaurant"] == 1
    assert rep.dropped["invalid_coordinates"] == 2
    assert rep.dropped["invalid_stars"] == 1
    assert rep.dropped["duplicate_business_id"] == 1
    assert rep.rows_out == len(out) == 3
    assert rep.rows_in - sum(rep.dropped.values()) == rep.rows_out


def test_clean_businesses_features():
    out, _ = clean_businesses(_biz_df([make_business(0)]))
    row = out.iloc[0]
    assert row["cuisines"] == ["Pizza"]  # "Restaurants" is not a cuisine
    assert row["wifi"] == "free"
    validate("restaurants", assign_keys(out, "business_id", "restaurant_key"))


# ---------------------------------------------------------------- reviews & interactions


def _rev_df(rows):
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ms]")
    return df.astype({"stars": "float32"})


def test_clean_reviews_rules():
    rows = [make_review(i) for i in range(6)]
    rows[0]["stars"] = 3.5
    rows[1]["date"] = "2001-01-01 00:00:00"
    rows[2]["business_id"] = "unknown"
    rows[3]["user_id"] = None
    out, rep = clean_reviews(_rev_df(rows), {f"b{i}" for i in range(5)})
    assert rep.dropped == {
        "null_key_field": 1,
        "duplicate_review_id": 0,
        "invalid_stars": 1,
        "date_before_yelp": 1,
        "business_not_kept": 1,
    }
    assert out["stars"].dtype == "int8"
    validate("reviews", out)


def test_clean_reviews_drops_future_dates():
    rows = [make_review(0), make_review(1) | {"date": "2030-01-01 00:00:00"}]
    _, rep = clean_reviews(_rev_df(rows), {"b0", "b1"}, as_of=pd.Timestamp("2025-01-01"))
    assert rep.dropped["date_after_snapshot"] == 1


def test_build_interactions_keeps_latest_rating():
    rev = _rev_df(
        [
            {
                "review_id": "r1",
                "user_id": "u",
                "business_id": "b",
                "stars": 2.0,
                "date": "2018-01-01 00:00:00",
            },
            {
                "review_id": "r2",
                "user_id": "u",
                "business_id": "b",
                "stars": 5.0,
                "date": "2020-01-01 00:00:00",
            },
            {
                "review_id": "r3",
                "user_id": "u",
                "business_id": "c",
                "stars": 4.0,
                "date": "2019-01-01 00:00:00",
            },
        ]
    ).astype({"stars": "int8"})
    inter = build_interactions(rev).set_index("business_id")
    assert inter.loc["b", "rating"] == 5
    assert inter.loc["b", "n_reviews"] == 2
    assert str(inter.loc["b", "first_ts"]) == "2018-01-01 00:00:00"
    validate("interactions", inter.reset_index())


def test_build_interactions_empty():
    assert build_interactions(_rev_df([make_review(0)]).iloc[:0]).empty


def test_interaction_schema_rejects_duplicate_pairs():
    rev = _rev_df([make_review(0)]).astype({"stars": "int8"})
    inter = build_interactions(rev)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate("interactions", pd.concat([inter, inter], ignore_index=True))


def test_clean_users():
    df = pd.DataFrame([make_user(i) for i in range(3)] + [make_user(0)])
    df["yelping_since"] = pd.to_datetime(df["yelping_since"]).astype("datetime64[ms]")
    out, rep = clean_users(df, {"u0", "u1"})
    assert rep.dropped["duplicate_user_id"] == 1
    assert rep.dropped["no_kept_activity"] == 1
    assert out.set_index("user_id").loc["u0", "n_elite_years"] == 2
    validate("users", assign_keys(out, "user_id", "user_key"))


def test_referential_integrity_reports_orphans():
    r = pd.DataFrame({"business_id": ["b0"]})
    u = pd.DataFrame({"user_id": ["u0"]})
    i = pd.DataFrame({"user_id": ["u0", "uX"], "business_id": ["b0", "bX"]})
    problems = referential_integrity(r, i, u)
    assert len(problems) == 2


# ---------------------------------------------------------------- filters


def test_k_core_iterates_to_fixed_point():
    # u3 has 2 interactions; one is with item c, which only u3 rated. Removing c
    # pushes u3 below 2, which then pushes item b below 2.
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "business_id": ["a", "b", "a", "d", "b", "c"],
        }
    )
    out = k_core(df, min_user=2, min_item=2)
    assert out.empty


def test_k_core_result_satisfies_thresholds():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "user_id": rng.integers(0, 50, 600).astype(str),
            "business_id": rng.integers(0, 40, 600).astype(str),
        }
    ).drop_duplicates()
    out = k_core(df, min_user=5, min_item=5)
    assert (out["user_id"].value_counts() >= 5).all()
    assert (out["business_id"].value_counts() >= 5).all()


def test_k_core_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        k_core(pd.DataFrame({"user_id": [], "business_id": []}), min_user=0, min_item=1)


def test_id_encoder_roundtrip_and_unknowns():
    df = pd.DataFrame({"user_id": ["b", "a", "b"], "business_id": ["x", "y", "y"]})
    enc = IdEncoder.fit(df)
    assert list(enc.user_ids) == ["a", "b"]  # deterministic order
    out = enc.transform(df)
    assert out["user_idx"].tolist() == [1, 0, 1]
    new = pd.DataFrame({"user_id": ["a", "zzz"], "business_id": ["x", "x"]})
    assert len(enc.transform(new)) == 1
    assert enc.transform(new, drop_unknown=False)["user_idx"].tolist() == [0, -1]


# ---------------------------------------------------------------- pipeline end to end


def test_pipeline_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    biz = [make_business(i) for i in range(5)]
    biz.append(make_business(99) | {"categories": "Dentists"})
    write_jsonl(raw / get_spec("business").filename, biz)
    write_jsonl(raw / get_spec("review").filename, [make_review(i) for i in range(40)])
    write_jsonl(raw / get_spec("user").filename, [make_user(i) for i in range(5)])  # u5,u6 missing
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    for e in ("business", "review", "user"):
        convert_entity(e, raw, paths.data_interim)

    report = run_pipeline(paths)
    assert report["validation"] == "passed"
    assert report["rows"]["restaurants"] == 5
    assert report["users_without_profile"] == 2
    inter = load_processed("interactions", paths=paths)
    assert len(inter) == report["rows"]["interactions"]
    assert set(inter["business_id"]) <= {f"b{i}" for i in range(5)}
    assert (paths.data_processed / "cleaning_report.json").is_file()
    # No tip or check-in files were ingested: recorded, and empty tables written.
    assert report["missing_sources"] == ["tip", "checkin"]
    assert report["rows"]["tips"] == report["rows"]["checkins"] == 0
    assert load_processed("implicit_events", paths=paths).empty


def test_load_processed_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="pipeline"):
        load_processed("interactions", paths=ProjectPaths(root=tmp_path, data_dir=tmp_path))


def test_all_entities_known():
    assert set(ENTITIES) == {"business", "review", "user", "checkin", "tip"}
