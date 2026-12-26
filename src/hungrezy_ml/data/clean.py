"""Phase 2: clean the ingested Yelp tables into modelling-ready datasets.

Every cleaning rule is a named, counted step: `CleaningReport` records how many rows each
rule removed, so the effect of cleaning can be audited instead of trusted.

Leakage note: nothing here is *fitted* on the data (no scaling, no imputation from
statistics). Filters that depend on activity counts (k-core) live in `filters.py` and must
be applied to the training split only. Over the full history they would use the future.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# "Restaurants" and "Food" say what a place is, not what it serves, so they are not cuisines.
GENERIC_CATEGORIES = frozenset({"Restaurants", "Food"})
VALID_BUSINESS_STARS = frozenset(np.arange(1.0, 5.01, 0.5).round(1))
YELP_FOUNDED = pd.Timestamp("2004-07-01")

BOOL_ATTRIBUTES = {
    "RestaurantsDelivery": "delivery",
    "RestaurantsTakeOut": "takeout",
    "OutdoorSeating": "outdoor_seating",
    "GoodForKids": "good_for_kids",
    "RestaurantsReservations": "reservations",
    "WheelchairAccessible": "wheelchair_accessible",
}
CATEGORICAL_ATTRIBUTES = {"Alcohol": "alcohol", "WiFi": "wifi", "NoiseLevel": "noise_level"}


@dataclass
class CleaningReport:
    table: str
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def drop(self, df: pd.DataFrame, mask: pd.Series, rule: str) -> pd.DataFrame:
        """Remove rows where `mask` is True and record the count under `rule`."""
        n = int(mask.sum())
        self.dropped[rule] = self.dropped.get(rule, 0) + n
        return df.loc[~mask] if n else df


# ---------------------------------------------------------------- attribute parsing


def parse_attr_value(raw: Any) -> Any:
    """Parse one Yelp attribute value.

    Yelp stores attributes as Python-literal *strings*: "True", "u'free'", "'none'",
    "{'garage': False}". `ast.literal_eval` evaluates literals only and never runs code,
    unlike `eval`. Unparseable strings are returned stripped; "None" and "none" become None.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    try:
        val = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        val = raw.strip()
    if isinstance(val, str):
        val = val.strip().strip("'\"").lower()
        if val in {"none", ""}:
            return None
        if val.startswith("u'"):
            val = val[2:].rstrip("'")
    return val


def parse_categories(raw: str | None) -> list[str]:
    if not raw or not isinstance(raw, str):
        return []
    seen: dict[str, None] = {}  # keeps order and removes duplicates
    for c in raw.split(","):
        c = c.strip()
        if c:
            seen[c] = None
    return list(seen)


def extract_attributes(attr_json: str | None) -> dict[str, Any]:
    """Turn the attributes JSON text into flat model features."""
    out: dict[str, Any] = {"price_range": np.nan}
    out |= dict.fromkeys(BOOL_ATTRIBUTES.values())
    out |= dict.fromkeys(CATEGORICAL_ATTRIBUTES.values())
    if not attr_json:
        return out
    try:
        attrs = json.loads(attr_json)
    except (TypeError, json.JSONDecodeError):
        return out
    if not isinstance(attrs, dict):
        return out

    price = parse_attr_value(attrs.get("RestaurantsPriceRange2"))
    try:
        price = int(price)
        out["price_range"] = price if 1 <= price <= 4 else np.nan
    except (TypeError, ValueError):
        pass
    for key, name in BOOL_ATTRIBUTES.items():
        v = parse_attr_value(attrs.get(key))
        out[name] = v if isinstance(v, bool) else None
    for key, name in CATEGORICAL_ATTRIBUTES.items():
        v = parse_attr_value(attrs.get(key))
        out[name] = str(v) if v is not None else None
    return out


# ---------------------------------------------------------------- businesses


def clean_businesses(
    df: pd.DataFrame, *, restaurants_only: bool = True
) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport("restaurants", rows_in=len(df))
    df = rep.drop(df, df["business_id"].isna(), "null_business_id")
    df = rep.drop(df, df["business_id"].duplicated(keep="first"), "duplicate_business_id")

    df = df.assign(categories_list=df["categories"].map(parse_categories))
    if restaurants_only:
        is_rest = df["categories_list"].map(lambda cs: "Restaurants" in cs)
        df = rep.drop(df, ~is_rest, "not_a_restaurant")

    bad_geo = (
        df["latitude"].isna()
        | df["longitude"].isna()
        | ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
        | ((df["latitude"] == 0) & (df["longitude"] == 0))  # null island: missing data
    )
    df = rep.drop(df, bad_geo, "invalid_coordinates")
    df = rep.drop(df, ~df["stars"].round(1).isin(VALID_BUSINESS_STARS), "invalid_stars")
    df = rep.drop(df, df["review_count"].isna() | (df["review_count"] < 0), "invalid_review_count")

    attrs = pd.DataFrame([extract_attributes(a) for a in df["attributes"]], index=df.index).astype(
        {"price_range": "Float32"}
    )
    out = pd.concat(
        [
            df[["business_id", "name", "address", "postal_code", "latitude", "longitude"]],
            pd.DataFrame(
                {
                    "city": df["city"].str.strip().str.title(),
                    "state": df["state"].str.strip().str.upper(),
                    "stars": df["stars"].astype("float32"),
                    "review_count": df["review_count"].astype("int32"),
                    "is_open": df["is_open"].fillna(0).astype("int8"),
                    "categories": df["categories_list"],
                    "cuisines": df["categories_list"].map(
                        lambda cs: [c for c in cs if c not in GENERIC_CATEGORIES]
                    ),
                    "hours": df["hours"],
                },
                index=df.index,
            ),
            attrs,
        ],
        axis=1,
    ).reset_index(drop=True)
    rep.rows_out = len(out)
    return out, rep


# ---------------------------------------------------------------- reviews


def clean_reviews(
    df: pd.DataFrame,
    valid_business_ids: set[str] | pd.Index,
    *,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean review rows. `as_of` is the dataset snapshot date; later reviews are dropped."""
    rep = CleaningReport("reviews", rows_in=len(df))
    key_null = df[["review_id", "user_id", "business_id", "stars", "date"]].isna().any(axis=1)
    df = rep.drop(df, key_null, "null_key_field")
    df = rep.drop(df, df["review_id"].duplicated(keep="first"), "duplicate_review_id")
    is_int_star = df["stars"].between(1, 5) & (df["stars"] == df["stars"].round())
    df = rep.drop(df, ~is_int_star, "invalid_stars")
    df = rep.drop(df, df["date"] < YELP_FOUNDED, "date_before_yelp")
    if as_of is not None:
        df = rep.drop(df, df["date"] > as_of, "date_after_snapshot")
    df = rep.drop(df, ~df["business_id"].isin(valid_business_ids), "business_not_kept")

    out = df.assign(stars=df["stars"].astype("int8")).reset_index(drop=True)
    for c in ("useful", "funny", "cool"):
        if c in out:
            out[c] = out[c].fillna(0).clip(lower=0).astype("int32")
    rep.rows_out = len(out)
    return out, rep


def build_interactions(reviews: pd.DataFrame) -> pd.DataFrame:
    """One row per (user, business).

    Some users review the same place more than once. For a user-item matrix each pair must
    appear once: we keep the *latest* rating (current opinion), the first and last review
    times, and the review count. The first time is what time-based splits must use to
    decide when the pair entered the data.
    """
    if reviews.empty:
        return pd.DataFrame(
            {
                "user_id": pd.Series(dtype="str"),
                "business_id": pd.Series(dtype="str"),
                "rating": pd.Series(dtype="int8"),
                "first_ts": pd.Series(dtype="datetime64[ms]"),
                "last_ts": pd.Series(dtype="datetime64[ms]"),
                "n_reviews": pd.Series(dtype="int32"),
            }
        )
    r = reviews.sort_values(["user_id", "business_id", "date", "review_id"], kind="stable")
    g = r.groupby(["user_id", "business_id"], sort=False, observed=True)
    out = g.agg(
        rating=("stars", "last"),
        first_ts=("date", "min"),
        last_ts=("date", "max"),
        n_reviews=("review_id", "size"),
    ).reset_index()
    return out.astype({"rating": "int8", "n_reviews": "int32"})


# ---------------------------------------------------------------- users


def clean_users(
    df: pd.DataFrame, active_user_ids: set[str] | pd.Index
) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport("users", rows_in=len(df))
    df = rep.drop(df, df["user_id"].isna(), "null_user_id")
    df = rep.drop(df, df["user_id"].duplicated(keep="first"), "duplicate_user_id")
    df = rep.drop(df, ~df["user_id"].isin(active_user_ids), "no_kept_activity")
    elite = df["elite"].fillna("").astype(str)
    out = pd.DataFrame(
        {
            "user_id": df["user_id"],
            "yelping_since": df["yelping_since"],
            "yelp_review_count": df["review_count"].fillna(0).astype("int32"),
            "yelp_average_stars": df["average_stars"].astype("float32"),
            "fans": df["fans"].fillna(0).astype("int32"),
            "n_elite_years": elite.map(
                lambda s: len({y for y in s.replace(" ", "").split(",") if y.isdigit()})
            ).astype("int16"),
        }
    ).reset_index(drop=True)
    rep.rows_out = len(out)
    return out, rep
