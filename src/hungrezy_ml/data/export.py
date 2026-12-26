"""Export the cleaned restaurant catalog for the HUNGREZY-B backend.

The backend must hold exactly the restaurants the models know, or ML recommendations
point at places the database doesn't have. So the backend does not filter Yelp's raw
business file itself: it imports this file, produced by the same cleaning code the models
are trained on. One line per restaurant, JSON (JSON Lines), so the Node side can stream it
without a Parquet library.

Each line is validated on the backend by a Zod schema mirroring CATALOG_FIELDS
(HUNGREZY-B: src/scripts/catalog.ts).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hungrezy_ml.data.clean import BOOL_ATTRIBUTES, CATEGORICAL_ATTRIBUTES

CATALOG_VERSION = 1
CATALOG_FIELDS = (
    "business_id",
    "name",
    "address",
    "city",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "categories",
    "cuisines",
    "price_range",
    "is_open",
    "stars",
    "review_count",
    "hours",
    "attributes",
)
ATTRIBUTE_COLUMNS = (*BOOL_ATTRIBUTES.values(), *CATEGORICAL_ATTRIBUTES.values())


def _clean(v: Any) -> Any:
    """JSON has no NaN or NA: map every missing value to null."""
    if v is None or v is pd.NA:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):  # numpy scalar
        return _clean(v.item())
    return v


def _hours(raw: Any) -> dict[str, str] | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def catalog_records(restaurants: pd.DataFrame) -> list[dict[str, Any]]:
    present_attrs = [c for c in ATTRIBUTE_COLUMNS if c in restaurants.columns]
    records = []
    for row in restaurants.to_dict(orient="records"):
        price = _clean(row.get("price_range"))
        records.append(
            {
                "catalog_version": CATALOG_VERSION,
                "business_id": row["business_id"],
                "name": _clean(row.get("name")) or "",
                "address": _clean(row.get("address")),
                "city": _clean(row.get("city")) or "",
                "state": _clean(row.get("state")) or "",
                "postal_code": _clean(row.get("postal_code")),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "categories": list(row.get("categories") or []),
                "cuisines": list(row.get("cuisines") or []),
                "price_range": int(price) if price is not None else None,
                "is_open": bool(_clean(row.get("is_open"))),
                "stars": _clean(row.get("stars")),
                "review_count": int(_clean(row.get("review_count")) or 0),
                "hours": _hours(row.get("hours")),
                "attributes": {c: _clean(row.get(c)) for c in present_attrs},
            }
        )
    return records


def export_catalog(restaurants: pd.DataFrame, path: Path) -> int:
    """Write the catalog as JSON Lines (atomically). Returns the number of restaurants."""
    tmp = path.with_suffix(".jsonl.tmp")
    records = catalog_records(restaurants)
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)
    return len(records)
