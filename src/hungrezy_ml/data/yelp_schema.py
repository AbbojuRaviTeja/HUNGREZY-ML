"""Explicit schemas for the five Yelp Open Dataset files.

Why explicit: letting pandas infer types chunk by chunk gives inconsistent dtypes (a column
that is all-null in one chunk becomes `object`, int columns turn into float once one value
is missing). A fixed Arrow schema makes every chunk, and every run, produce identical types.

Ingestion (Phase 1) is about faithful, typed storage only. Semantic checks (stars in 1..5,
coordinates in range, duplicate IDs) belong to Phase 2 validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa

# Yelp timestamps look like "2018-07-07 22:09:11", in local time with no time zone.
YELP_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# Milliseconds, not seconds: Parquet has no second unit, so pyarrow would store "s" as "ms"
# anyway and the on-disk schema would not match the declared one.
TIMESTAMP_TYPE = pa.timestamp("ms")


@dataclass(frozen=True, slots=True)
class EntitySpec:
    name: str
    filename: str
    schema: pa.Schema
    """Final on-disk schema (timestamps already parsed)."""
    json_columns: frozenset[str] = frozenset()
    """Nested objects (dicts) stored as JSON text; Phase 2 decides how to flatten them."""
    datetime_columns: frozenset[str] = frozenset()

    def staging_schema(self) -> pa.Schema:
        """Schema used while parsing: datetime columns are still strings at this point."""
        return pa.schema(
            pa.field(f.name, pa.string()) if f.name in self.datetime_columns else f
            for f in self.schema
        )


_COMPLIMENTS = [
    "hot",
    "more",
    "profile",
    "cute",
    "list",
    "note",
    "plain",
    "cool",
    "funny",
    "writer",
    "photos",
]

ENTITIES: dict[str, EntitySpec] = {
    "business": EntitySpec(
        name="business",
        filename="yelp_academic_dataset_business.json",
        schema=pa.schema(
            [
                ("business_id", pa.string()),
                ("name", pa.string()),
                ("address", pa.string()),
                ("city", pa.string()),
                ("state", pa.string()),
                ("postal_code", pa.string()),  # string: leading zeros, Canadian codes
                ("latitude", pa.float64()),
                ("longitude", pa.float64()),
                ("stars", pa.float32()),
                ("review_count", pa.int32()),
                ("is_open", pa.int8()),
                ("attributes", pa.string()),
                ("categories", pa.string()),
                ("hours", pa.string()),
            ]
        ),
        json_columns=frozenset({"attributes", "hours"}),
    ),
    "review": EntitySpec(
        name="review",
        filename="yelp_academic_dataset_review.json",
        schema=pa.schema(
            [
                ("review_id", pa.string()),
                ("user_id", pa.string()),
                ("business_id", pa.string()),
                ("stars", pa.float32()),  # float: some dumps write 5.0, which int would reject
                ("useful", pa.int32()),
                ("funny", pa.int32()),
                ("cool", pa.int32()),
                ("text", pa.string()),
                ("date", TIMESTAMP_TYPE),
            ]
        ),
        datetime_columns=frozenset({"date"}),
    ),
    "user": EntitySpec(
        name="user",
        filename="yelp_academic_dataset_user.json",
        schema=pa.schema(
            [
                ("user_id", pa.string()),
                ("name", pa.string()),
                ("review_count", pa.int32()),
                ("yelping_since", TIMESTAMP_TYPE),
                ("useful", pa.int32()),
                ("funny", pa.int32()),
                ("cool", pa.int32()),
                ("elite", pa.string()),  # comma-separated years
                ("friends", pa.string()),  # comma-separated user ids (can be very long)
                ("fans", pa.int32()),
                ("average_stars", pa.float32()),
                *[(f"compliment_{c}", pa.int32()) for c in _COMPLIMENTS],
            ]
        ),
        datetime_columns=frozenset({"yelping_since"}),
    ),
    "checkin": EntitySpec(
        name="checkin",
        filename="yelp_academic_dataset_checkin.json",
        schema=pa.schema(
            [
                ("business_id", pa.string()),
                ("date", pa.string()),  # comma-separated timestamps; exploded in Phase 2
            ]
        ),
    ),
    "tip": EntitySpec(
        name="tip",
        filename="yelp_academic_dataset_tip.json",
        schema=pa.schema(
            [
                ("user_id", pa.string()),
                ("business_id", pa.string()),
                ("text", pa.string()),
                ("date", TIMESTAMP_TYPE),
                ("compliment_count", pa.int32()),
            ]
        ),
        datetime_columns=frozenset({"date"}),
    ),
}


def get_spec(entity: str) -> EntitySpec:
    try:
        return ENTITIES[entity]
    except KeyError:
        raise ValueError(f"Unknown entity {entity!r}; expected one of {sorted(ENTITIES)}") from None
