"""Pandera schemas for the processed datasets: a data contract checked on every pipeline run.

`lazy=True` in `validate` collects every failure, not just the first, so one run shows
all problems.

Three kinds of rule:
- Column rules: type, range, uniqueness, nullability.
- Null-fraction limits (`max_null_fraction`): for columns that may be missing, an upper
  bound on how often. A sudden jump (e.g. price_range missing for 95% of rows) means a
  parsing bug upstream, even though each single null is legal. The limits are generous
  first values; tighten them once a real run's quality report shows the actual rates.
- Cross-table rules (`cross_table_problems`): referential integrity between tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from hungrezy_ml.data.clean import YELP_FOUNDED

# Timestamps must fall inside Yelp's lifetime. The upper bound is "now": the pipeline
# already drops rows after the dataset snapshot, so this only catches parsing bugs.
_NOW = pd.Timestamp.now().floor("D") + pd.Timedelta(days=1)


def valid_timestamp(*, nullable: bool = False) -> Check:
    def check(s: pd.Series) -> pd.Series:
        ok = s.between(YELP_FOUNDED, _NOW)
        return ok | s.isna() if nullable else ok

    return Check(check, error=f"timestamp outside [{YELP_FOUNDED.date()}, today]")


# A fraction over a handful of rows is noise (one missing value in a 2-row sample is
# "50% null"), so the limits only apply to tables at least this large.
MIN_ROWS_FOR_NULL_FRACTION = 100


def max_null_fraction(limits: dict[str, float]) -> list[Check]:
    return [
        Check(
            lambda d, c=col, lim=limit: (
                len(d) < MIN_ROWS_FOR_NULL_FRACTION or d[c].isna().mean() <= lim
            ),
            error=f"{col}: more than {limit:.0%} null",
        )
        for col, limit in limits.items()
    ]


def is_list(s: pd.Series) -> pd.Series:
    return s.map(lambda v: isinstance(v, list))


def contiguous_key(col: str) -> Check:
    """Surrogate keys must be exactly 0..n-1: unique, no gaps."""
    return Check(
        lambda d: bool(np.array_equal(np.sort(d[col].to_numpy()), np.arange(len(d)))),
        error=f"{col} is not a contiguous 0..n-1 key",
    )


RESTAURANTS = DataFrameSchema(
    {
        "business_id": Column(str, unique=True, nullable=False),
        "restaurant_key": Column("int32", unique=True),
        "name": Column(str, nullable=True),
        "latitude": Column(float, Check.in_range(-90, 90)),
        "longitude": Column(float, Check.in_range(-180, 180)),
        "stars": Column("float32", Check.isin([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])),
        "review_count": Column("int32", Check.ge(0)),
        "is_open": Column("int8", Check.isin([0, 1])),
        "categories": Column(object, Check(is_list)),
        "cuisines": Column(object, Check(is_list)),
        "price_range": Column("Float32", Check.in_range(1, 4), nullable=True),
    },
    checks=[
        contiguous_key("restaurant_key"),
        *max_null_fraction({"name": 0.01, "city": 0.01, "postal_code": 0.2, "price_range": 0.7}),
    ],
    strict=False,
    coerce=False,
)

REVIEWS = DataFrameSchema(
    {
        "review_id": Column(str, unique=True),
        "user_id": Column(str),
        "business_id": Column(str),
        "stars": Column("int8", Check.in_range(1, 5)),
        "date": Column("datetime64[ms]", valid_timestamp(), nullable=False),
    },
    strict=False,
)

INTERACTIONS = DataFrameSchema(
    {
        "user_id": Column(str),
        "business_id": Column(str),
        "rating": Column("int8", Check.in_range(1, 5)),
        "first_ts": Column("datetime64[ms]", valid_timestamp()),
        "last_ts": Column("datetime64[ms]", valid_timestamp()),
        "n_reviews": Column("int32", Check.ge(1)),
    },
    checks=[
        Check(lambda d: d["first_ts"] <= d["last_ts"], error="first_ts after last_ts"),
        Check(lambda d: ~d.duplicated(["user_id", "business_id"]), error="duplicate pair"),
    ],
    strict=False,
)

USERS = DataFrameSchema(
    {
        "user_id": Column(str, unique=True),
        "user_key": Column("int32", unique=True),
        "yelping_since": Column("datetime64[ms]", valid_timestamp(nullable=True), nullable=True),
        "yelp_review_count": Column("int32", Check.ge(0)),
        "fans": Column("int32", Check.ge(0)),
        "n_elite_years": Column("int16", Check.ge(0)),
    },
    # Users with activity but no profile row get NaT here; more than 10% would mean the
    # user file is badly out of step with the review and tip files.
    checks=[contiguous_key("user_key"), *max_null_fraction({"yelping_since": 0.1})],
    strict=False,
)

TIPS = DataFrameSchema(
    {
        "user_id": Column(str),
        "business_id": Column(str),
        "tip_ts": Column("datetime64[ms]", valid_timestamp()),
        "compliment_count": Column("int32", Check.ge(0)),
    },
    checks=[
        Check(
            lambda d: ~d.duplicated(["user_id", "business_id", "tip_ts"]),
            error="duplicate tip",
        )
    ],
    strict=False,
)

IMPLICIT_EVENTS = DataFrameSchema(
    {
        "user_id": Column(str),
        "business_id": Column(str),
        "event_type": Column("category", Check.isin(["tip", "view", "click", "save"])),
        "event_ts": Column("datetime64[ms]", valid_timestamp()),
        "source": Column("category", Check.isin(["yelp", "app"])),
    },
    strict=False,
)

APP_EVENTS = DataFrameSchema(
    {
        "event_id": Column("int64", Check.gt(0), unique=True),
        "user_id": Column(str, Check.str_startswith("app:")),
        "business_id": Column(str),
        "event_type": Column(
            "category",
            Check.isin(["impression", "view", "click", "save", "unsave", "dismiss"]),
        ),
        "event_ts": Column("datetime64[ms]", valid_timestamp()),
        "rank": Column("Int32", Check.ge(0), nullable=True),
        "model_version": Column(str),
    },
    strict=True,
)

CHECKINS = DataFrameSchema(
    {
        "business_id": Column(str),
        "checkin_ts": Column("datetime64[ms]", valid_timestamp()),
    },
    checks=[
        Check(lambda d: ~d.duplicated(["business_id", "checkin_ts"]), error="duplicate check-in")
    ],
    strict=False,
)

SCHEMAS: dict[str, DataFrameSchema] = {
    "restaurants": RESTAURANTS,
    "reviews": REVIEWS,
    "interactions": INTERACTIONS,
    "users": USERS,
    "tips": TIPS,
    "implicit_events": IMPLICIT_EVENTS,
    "checkins": CHECKINS,
    "app_events": APP_EVENTS,
}


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Validate one table; raises pandera.errors.SchemaErrors listing every failure."""
    return SCHEMAS[name].validate(df, lazy=True)


def referential_integrity(
    restaurants: pd.DataFrame, interactions: pd.DataFrame, users: pd.DataFrame
) -> list[str]:
    """Interactions must point at known restaurants and users."""
    return cross_table_problems(
        {"restaurants": restaurants, "interactions": interactions, "users": users}
    )


# (child table, column, parent table, parent column)
FOREIGN_KEYS = [
    ("reviews", "business_id", "restaurants", "business_id"),
    ("reviews", "user_id", "users", "user_id"),
    ("interactions", "business_id", "restaurants", "business_id"),
    ("interactions", "user_id", "users", "user_id"),
    ("tips", "business_id", "restaurants", "business_id"),
    ("tips", "user_id", "users", "user_id"),
    ("implicit_events", "business_id", "restaurants", "business_id"),
    ("implicit_events", "user_id", "users", "user_id"),
    ("checkins", "business_id", "restaurants", "business_id"),
]


def cross_table_problems(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Check every foreign key in FOREIGN_KEYS whose child and parent tables are present."""
    problems = []
    for child, col, parent, pcol in FOREIGN_KEYS:
        if child not in tables or parent not in tables:
            continue
        orphans = ~tables[child][col].isin(tables[parent][pcol])
        if orphans.any():
            problems.append(f"{int(orphans.sum())} {child}.{col} values missing from {parent}")
    return problems


__all__ = [
    "FOREIGN_KEYS",
    "SCHEMAS",
    "cross_table_problems",
    "pa",
    "referential_integrity",
    "validate",
]
