import pandas as pd
import pandera.errors
import pytest

from hungrezy_ml.data.clean import CleaningReport
from hungrezy_ml.data.implicit import (
    assign_keys,
    build_implicit_events,
    clean_checkins,
    clean_tips,
    merge_reports,
)
from hungrezy_ml.data.validation import cross_table_problems, validate

# ---------------------------------------------------------------- check-ins


def _checkins(rows):
    return pd.DataFrame(rows, columns=["business_id", "date"])


def test_clean_checkins_explodes_and_counts_events():
    df = _checkins(
        [
            ("b0", "2016-04-26 19:49:16, 2016-08-30 18:36:57, 2016-08-30 18:36:57"),  # 1 dup
            ("b1", "2017-01-01 10:00:00,not-a-date, 2001-01-01 00:00:00"),
            ("x9", "2016-01-01 00:00:00, 2016-01-02 00:00:00"),  # not a kept restaurant
            ("b2", None),
        ]
    )
    out, rep = clean_checkins(df, {"b0", "b1", "b2"}, as_of=pd.Timestamp("2016-12-31"))

    assert rep.rows_in == 8  # events, not businesses
    assert rep.dropped == {
        "business_not_kept": 2,
        "unparseable_timestamp": 1,
        "date_before_yelp": 1,
        "date_after_snapshot": 1,  # b1's 2017 event
        "duplicate_checkin": 1,
    }
    assert rep.rows_in - sum(rep.dropped.values()) == rep.rows_out == len(out) == 2
    assert out["business_id"].tolist() == ["b0", "b0"]
    assert out["checkin_ts"].is_monotonic_increasing
    validate("checkins", out)


def test_clean_checkins_with_nothing_kept_is_empty_and_typed():
    out, rep = clean_checkins(_checkins([("x", "2016-01-01 00:00:00")]), {"b0"})
    assert out.empty
    assert rep.rows_out == 0
    assert str(out["checkin_ts"].dtype) == "datetime64[ms]"
    validate("checkins", out)


def test_checkin_schema_rejects_duplicates():
    out, _ = clean_checkins(_checkins([("b0", "2016-04-26 19:49:16")]), {"b0"})
    with pytest.raises(pandera.errors.SchemaErrors):
        validate("checkins", pd.concat([out, out], ignore_index=True))


def test_merge_reports_sums_chunks():
    a = CleaningReport("checkins", rows_in=5, rows_out=3, dropped={"x": 2})
    b = CleaningReport("checkins", rows_in=4, rows_out=3, dropped={"x": 1, "y": 0})
    m = merge_reports("checkins", [a, b])
    assert (m.rows_in, m.rows_out, m.dropped) == (9, 6, {"x": 3, "y": 0})


# ---------------------------------------------------------------- tips


def _tips(rows):
    df = pd.DataFrame(rows, columns=["user_id", "business_id", "date", "compliment_count"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ms]")
    return df


def test_clean_tips_rules():
    df = _tips(
        [
            ("u0", "b0", "2012-05-18 02:17:21", 2),
            ("u0", "b0", "2012-05-18 02:17:21", 2),  # duplicate
            ("u1", "b0", "2001-01-01 00:00:00", 0),  # before Yelp
            ("u2", "b0", "2030-01-01 00:00:00", 0),  # after snapshot
            ("u3", "zz", "2012-01-01 00:00:00", 0),  # restaurant not kept
            (None, "b0", "2012-01-01 00:00:00", 0),  # null user
            ("u4", "b1", "2013-01-01 00:00:00", None),  # missing count -> 0
        ]
    )
    out, rep = clean_tips(df, {"b0", "b1"}, as_of=pd.Timestamp("2025-01-01"))
    assert rep.dropped == {
        "null_key_field": 1,
        "date_before_yelp": 1,
        "date_after_snapshot": 1,
        "business_not_kept": 1,
        "duplicate_tip": 1,
    }
    assert out["user_id"].tolist() == ["u0", "u4"]
    assert out["compliment_count"].tolist() == [2, 0]
    assert "text" not in out
    validate("tips", out)


def test_implicit_events_are_separate_unpolarised_events():
    tips, _ = clean_tips(
        _tips([("u1", "b0", "2013-01-01 00:00:00", 0), ("u0", "b1", "2012-01-01 00:00:00", 0)]),
        {"b0", "b1"},
    )
    events = build_implicit_events(tips)
    assert events["event_type"].tolist() == ["tip", "tip"]
    assert events["source"].tolist() == ["yelp", "yelp"]
    assert "rating" not in events  # implicit feedback has no polarity
    assert events["user_id"].tolist() == ["u0", "u1"]  # sorted by user, then time
    validate("implicit_events", events)


# ---------------------------------------------------------------- keys and integrity


def test_assign_keys_is_deterministic_and_contiguous():
    a = assign_keys(pd.DataFrame({"user_id": ["c", "a", "b"]}), "user_id", "user_key")
    b = assign_keys(pd.DataFrame({"user_id": ["b", "c", "a"]}), "user_id", "user_key")
    assert a.equals(b)
    assert a.set_index("user_id")["user_key"].to_dict() == {"a": 0, "b": 1, "c": 2}
    assert str(a["user_key"].dtype) == "int32"


def test_null_fraction_limit_applies_only_at_scale():
    def users(n, n_missing):
        df = pd.DataFrame(
            {
                "user_id": [f"u{i:04d}" for i in range(n)],
                "yelping_since": pd.to_datetime(["2015-01-01"] * n).astype("datetime64[ms]"),
                "yelp_review_count": pd.Series([1] * n, dtype="int32"),
                "fans": pd.Series([0] * n, dtype="int32"),
                "n_elite_years": pd.Series([0] * n, dtype="int16"),
            }
        )
        df.loc[: n_missing - 1, "yelping_since"] = pd.NaT
        return assign_keys(df, "user_id", "user_key")

    validate("users", users(10, 5))  # 50% null, but too few rows to judge
    validate("users", users(200, 20))  # 10%: at the limit
    with pytest.raises(pandera.errors.SchemaErrors, match="yelping_since: more than 10% null"):
        validate("users", users(200, 40))  # 20%


def test_cross_table_problems_checks_every_foreign_key():
    tables = {
        "restaurants": pd.DataFrame({"business_id": ["b0"]}),
        "users": pd.DataFrame({"user_id": ["u0"]}),
        "tips": pd.DataFrame({"user_id": ["u0", "uX"], "business_id": ["b0", "b0"]}),
        "checkins": pd.DataFrame({"business_id": ["b0", "bX", "bY"]}),
    }
    assert cross_table_problems(tables) == [
        "1 tips.user_id values missing from users",
        "2 checkins.business_id values missing from restaurants",
    ]
