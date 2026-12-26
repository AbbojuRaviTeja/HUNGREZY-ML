"""Load the ingested Parquet files.

Always pass `columns=` for the big tables. On a machine with about 8 GB of RAM, loading
every column of `review` (the text column especially) will not fit, while
`columns=["user_id", "business_id", "stars", "date"]` loads quickly.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.ingest import manifest_path
from hungrezy_ml.data.yelp_schema import get_spec


def entity_path(
    entity: str, *, sample: int | None = None, paths: ProjectPaths | None = None
) -> Path:
    get_spec(entity)  # validates the name
    paths = paths or get_paths()
    suffix = f".sample{sample}" if sample else ""
    return paths.data_interim / f"{entity}{suffix}.parquet"


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: uv run python -m hungrezy_ml.data.ingest --entity "
            f"{path.name.split('.')[0]}"
        )
    return path


def load_entity(
    entity: str,
    *,
    columns: Sequence[str] | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    sample: int | None = None,
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """Read an ingested entity. `filters` are pushed down to Parquet, e.g. [("stars", ">=", 4)]."""
    path = _require(entity_path(entity, sample=sample, paths=paths))
    if columns is not None:
        unknown = set(columns) - set(get_spec(entity).schema.names)
        if unknown:
            raise ValueError(f"Unknown columns for {entity}: {sorted(unknown)}")
    return pd.read_parquet(path, columns=list(columns) if columns else None, filters=filters)


def entity_info(
    entity: str, *, sample: int | None = None, paths: ProjectPaths | None = None
) -> dict[str, Any]:
    """Row count, schema and ingest manifest, read from metadata without loading any data."""
    path = _require(entity_path(entity, sample=sample, paths=paths))
    meta = pq.ParquetFile(path).metadata
    mpath = manifest_path(path)
    return {
        "path": str(path),
        "rows": meta.num_rows,
        "row_groups": meta.num_row_groups,
        "bytes": path.stat().st_size,
        "columns": pq.read_schema(path).names,
        "manifest": json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else None,
    }
