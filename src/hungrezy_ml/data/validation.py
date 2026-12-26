"""Pandera schemas for the processed datasets: a data contract checked on every pipeline run.

`lazy=True` in `validate_all` collects every failure, not just the first, so one run
shows all problems.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

RESTAURANTS = DataFrameSchema(
    {
        "business_id": Column(str, unique=True, nullable=False),
        "name": Column(str, nullable=True),
        "latitude": Column(float, Check.in_range(-90, 90)),
        "longitude": Column(float, Check.in_range(-180, 180)),
        "stars": Column("float32", Check.isin([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])),
        "review_count": Column("int32", Check.ge(0)),
        "is_open": Column("int8", Check.isin([0, 1])),
        "categories": Column(object, Check(lambda s: s.map(lambda v: isinstance(v, list)))),
        "cuisines": Column(object, Check(lambda s: s.map(lambda v: isinstance(v, list)))),
        "price_range": Column("Float32", Check.in_range(1, 4), nullable=True),
    },
    strict=False,
    coerce=False,
)

REVIEWS = DataFrameSchema(
    {
        "review_id": Column(str, unique=True),
        "user_id": Column(str),
        "business_id": Column(str),
        "stars": Column("int8", Check.in_range(1, 5)),
        "date": Column("datetime64[ms]", nullable=False),
    },
    strict=False,
)

INTERACTIONS = DataFrameSchema(
    {
        "user_id": Column(str),
        "business_id": Column(str),
        "rating": Column("int8", Check.in_range(1, 5)),
        "first_ts": Column("datetime64[ms]"),
        "last_ts": Column("datetime64[ms]"),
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
        "yelp_review_count": Column("int32", Check.ge(0)),
        "fans": Column("int32", Check.ge(0)),
        "n_elite_years": Column("int16", Check.ge(0)),
    },
    strict=False,
)

SCHEMAS: dict[str, DataFrameSchema] = {
    "restaurants": RESTAURANTS,
    "reviews": REVIEWS,
    "interactions": INTERACTIONS,
    "users": USERS,
}


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Validate one table; raises pandera.errors.SchemaErrors listing every failure."""
    return SCHEMAS[name].validate(df, lazy=True)


def referential_integrity(
    restaurants: pd.DataFrame, interactions: pd.DataFrame, users: pd.DataFrame
) -> list[str]:
    """Cross-table checks that a single-table schema cannot express."""
    problems = []
    orphan_items = ~interactions["business_id"].isin(restaurants["business_id"])
    if orphan_items.any():
        problems.append(f"{int(orphan_items.sum())} interactions reference unknown restaurants")
    orphan_users = ~interactions["user_id"].isin(users["user_id"])
    if orphan_users.any():
        problems.append(f"{int(orphan_users.sum())} interactions reference unknown users")
    return problems


__all__ = ["SCHEMAS", "pa", "referential_integrity", "validate"]
