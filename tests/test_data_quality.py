"""Data tests: the processed-data contract and the serving-bundle contract reject bad data.

Each rule is shown to accept clean data AND to catch the specific defect (nulls, duplicates,
broken ids, out-of-range ratings and features, infinities). The last test runs the same checks
on the real processed Yelp tables when they exist (it is skipped until the pipeline has run).
"""

import copy

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest
import scipy.sparse as sp

from hungrezy_ml.config import get_paths
from hungrezy_ml.data.validation import SCHEMAS, cross_table_problems, validate
from hungrezy_ml.service.model_registry.bundle import build_bundle
from hungrezy_ml.service.model_registry.validation import check_bundle
from test_service import synthetic_data


def interactions() -> pd.DataFrame:
    ts = pd.to_datetime(["2019-01-01", "2019-02-01", "2019-03-01"]).astype("datetime64[ms]")
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2"],
            "business_id": ["b1", "b2", "b1"],
            "rating": np.array([5, 3, 4], dtype="int8"),
            "first_ts": ts,
            "last_ts": ts,
            "n_reviews": np.array([1, 1, 2], dtype="int32"),
        }
    )


def restaurants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "business_id": ["b1", "b2"],
            "restaurant_key": np.array([0, 1], dtype="int32"),
            "name": ["A", "B"],
            "latitude": [39.95, 27.95],
            "longitude": [-75.16, -82.46],
            "stars": np.array([4.5, 3.0], dtype="float32"),
            "review_count": np.array([10, 3], dtype="int32"),
            "is_open": np.array([1, 0], dtype="int8"),
            "categories": [["Restaurants", "Pizza"], ["Restaurants", "Sushi Bars"]],
            "cuisines": [["Pizza"], ["Sushi Bars"]],
            "price_range": pd.array([2.0, None], dtype="Float32"),
        }
    )


def test_clean_tables_pass():
    validate("interactions", interactions())
    validate("restaurants", restaurants())


def _rejects(name, df):
    with pytest.raises(pe.SchemaErrors):
        validate(name, df)


@pytest.mark.parametrize(
    "defect",
    [
        "null_user",
        "rating_zero",
        "rating_six",
        "duplicate_pair",
        "missing_column",
        "null_timestamp",
    ],
)
def test_interaction_defects_are_caught(defect):
    df = interactions()
    if defect == "null_user":
        df.loc[0, "user_id"] = None
    elif defect == "rating_zero":
        df.loc[0, "rating"] = 0
    elif defect == "rating_six":
        df.loc[0, "rating"] = 6
    elif defect == "duplicate_pair":
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    elif defect == "missing_column":
        df = df.drop(columns="rating")
    elif defect == "null_timestamp":
        df.loc[0, "first_ts"] = pd.NaT
    _rejects("interactions", df)


@pytest.mark.parametrize(
    "column,value",
    [
        ("latitude", 95.0),
        ("latitude", np.inf),
        ("longitude", -np.inf),
        ("latitude", np.nan),
        ("stars", 5.5),
        ("stars", 3.7),
        ("review_count", -1),
        ("is_open", 2),
        ("price_range", 5.0),
        ("business_id", "b1"),
    ],
)
def test_restaurant_defects_are_caught(column, value):
    df = restaurants()
    df.loc[1, column] = value  # business_id "b1" makes a duplicate id
    _rejects("restaurants", df)


def test_id_consistency_across_tables():
    tables = {
        "restaurants": restaurants(),
        "interactions": interactions(),
        "users": pd.DataFrame({"user_id": ["u1"]}),
    }
    problems = cross_table_problems(tables)
    assert problems == ["1 interactions.user_id values missing from users"]
    tables["interactions"].loc[0, "business_id"] = "ghost"
    assert len(cross_table_problems(tables)) == 2


# ------------------------------------------------------------------ serving bundle


@pytest.fixture(scope="module")
def bundle():
    inter, rest = synthetic_data()
    return build_bundle(inter, rest, version="vdata", als_factors=4, semantic_dim=None)


def test_clean_bundle_passes(bundle):
    assert check_bundle(bundle) == []


def _broken(bundle, fn):
    b = copy.deepcopy(bundle)
    fn(b)
    return check_bundle(b)


def _set_train_value(b, v):
    t = b.train.tocsr(copy=True).astype(np.float64)
    t.data[0] = v
    b.train = t


@pytest.mark.parametrize(
    "fn,expected",
    [
        (
            lambda b: b.items.__setitem__("business_id", [None, *list(b.items.business_id[1:])]),
            "null business_id",
        ),
        (lambda b: b.user_ids.__setitem__(1, b.user_ids[0]), "duplicate user"),
        (
            lambda b: setattr(b, "train", sp.csr_matrix((b.train.shape[0], b.train.shape[1] + 1))),
            "train",
        ),
        (lambda b: _set_train_value(b, 7.0), "ratings"),
        (lambda b: _set_train_value(b, np.inf), "ratings"),
        (
            lambda b: b.items.__setitem__("latitude", np.r_[np.inf, b.items.latitude[1:]]),
            "latitude",
        ),
        (lambda b: b.items.__setitem__("price_range", np.r_[9, b.items.price_range[1:]]), "price"),
        (
            lambda b: b.items.__setitem__("review_count", np.r_[-3, b.items.review_count[1:]]),
            "review_count",
        ),
        (lambda b: b.als.user_factors_.__setitem__((0, 0), np.inf), "ALS user factors"),
        (
            lambda b: setattr(b.popularity, "item_scores_", b.popularity.item_scores_[:-1]),
            "popularity",
        ),
    ],
)
def test_bundle_defects_are_caught(bundle, fn, expected):
    problems = _broken(bundle, fn)
    assert problems, expected
    assert any(expected.lower() in p.lower() for p in problems), problems


def test_unknown_price_and_coordinates_are_allowed(bundle):
    """Missing values are legitimate (Yelp omits price for many places); they are handled
    by the filters (unknown price passes a price filter, unknown location fails a radius
    filter), so validation must not reject them."""
    problems = _broken(
        bundle, lambda b: b.items.__setitem__("price_range", np.r_[np.nan, b.items.price_range[1:]])
    )
    assert problems == []


# ------------------------------------------------------------------ real processed data


def test_real_processed_tables_meet_the_contract():
    processed = get_paths().data_processed
    found = {
        n: processed / f"{n}.parquet" for n in SCHEMAS if (processed / f"{n}.parquet").is_file()
    }
    if not found:
        pytest.skip(f"no processed Yelp data in {processed}; run the data pipeline first")
    tables = {n: pd.read_parquet(p) for n, p in found.items()}
    for name, df in tables.items():
        validate(name, df)
        numeric = df.select_dtypes("number")
        assert np.isfinite(numeric.to_numpy(dtype=float, na_value=0.0)).all(), name
    assert cross_table_problems(tables) == []
