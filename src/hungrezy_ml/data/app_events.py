"""Behaviour of HUNGREZY's own users, exported from the HUNGREZY-B backend.

    # backend:  npm run export:interactions -- --out D:/HUNGREZY-data/app/interactions.jsonl
    uv run python -m hungrezy_ml.data.app_events D:/HUNGREZY-data/app/interactions.jsonl

Yelp is a fixed snapshot. App events are how the models keep learning after launch:
each import appends to processed/app_events.parquet, which retraining reads.

Why a separate table rather than more rows in implicit_events:
- App users are not Yelp users. Their IDs carry an "app:" prefix and are not in
  users.parquet, so they would break that table's foreign key, and mixing the two ID
  spaces is exactly the bug the prefix exists to prevent.
- Imports are incremental and must be idempotent. Exports can overlap, so rows are
  deduplicated on `event_id` (the backend's Interaction id).

Event semantics, kept as observed (weighting is a modelling choice, see recsys/signals.py):
  impression  shown in a list. Not a negative: being shown and not clicking is weak,
              position-biased evidence, and "missing = dislike" is ruled out.
  view, click, save          positive engagement of increasing strength.
  unsave, dismiss            explicit negative actions by the user.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.clean import CleaningReport

log = logging.getLogger(__name__)

SUPPORTED_EXPORT_VERSION = 1
APP_EVENT_TYPES = ("impression", "view", "click", "save", "unsave", "dismiss")
APP_USER_PREFIX = "app:"
APP_EVENT_COLUMNS = [
    "event_id",
    "user_id",
    "business_id",
    "event_type",
    "event_ts",
    "rank",
    "model_version",
]


def empty_app_events() -> pd.DataFrame:
    return _typed(pd.DataFrame({c: [] for c in APP_EVENT_COLUMNS}))


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(
        {
            "event_id": "int64",
            "user_id": "str",
            "business_id": "str",
            "event_type": pd.CategoricalDtype(APP_EVENT_TYPES),
            "event_ts": "datetime64[ms]",
            "rank": "Int32",
            "model_version": "str",
        }
    )


def read_export(path: Path) -> list[dict]:
    """Read the JSON Lines export. Malformed lines are kept as None and counted later."""
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = None
            rows.append(obj if isinstance(obj, dict) else {"_malformed": True})
    return rows


def clean_app_events(
    rows: list[dict],
    valid_business_ids: set[str] | pd.Index | None,
    *,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate exported rows. Every rejected row is counted under the rule that dropped it."""
    rep = CleaningReport("app_events", rows_in=len(rows))
    if not rows:
        return empty_app_events(), rep
    df = pd.DataFrame(rows)
    for col in [*APP_EVENT_COLUMNS, "export_version", "_malformed"]:
        if col not in df:
            df[col] = None

    df = rep.drop(df, df["_malformed"].fillna(False).astype(bool), "malformed_json")
    df = rep.drop(df, df["export_version"] != SUPPORTED_EXPORT_VERSION, "unsupported_version")
    df = rep.drop(
        df, df[["event_id", "user_id", "business_id", "event_ts"]].isna().any(axis=1), "null_key"
    )
    df = rep.drop(
        df, ~df["user_id"].astype(str).str.startswith(APP_USER_PREFIX), "user_not_app_namespace"
    )
    df = rep.drop(df, ~df["event_type"].isin(APP_EVENT_TYPES), "unknown_event_type")

    event_id = pd.to_numeric(df["event_id"], errors="coerce")
    df = rep.drop(df, event_id.isna() | (event_id <= 0), "bad_event_id")
    # utc=True parses the backend's ISO "...Z"; models work in naive UTC like the Yelp data.
    ts = pd.to_datetime(df["event_ts"], utc=True, errors="coerce", format="ISO8601")
    df = df.assign(event_ts=ts.dt.tz_localize(None))
    df = rep.drop(df, df["event_ts"].isna(), "unparseable_timestamp")
    if as_of is not None:
        df = rep.drop(df, df["event_ts"] > as_of, "timestamp_in_future")
    if valid_business_ids is not None:
        df = rep.drop(df, ~df["business_id"].isin(valid_business_ids), "business_not_in_catalog")
    df = rep.drop(df, df.duplicated("event_id"), "duplicate_event_id")

    rank = pd.to_numeric(df["rank"], errors="coerce")
    df = df.assign(
        event_id=pd.to_numeric(df["event_id"]).astype("int64"),
        rank=rank.where(rank >= 0).astype("Int32"),
        model_version=df["model_version"].where(df["model_version"].notna(), ""),
    )
    out = _typed(df[APP_EVENT_COLUMNS]).sort_values("event_id").reset_index(drop=True)
    rep.rows_out = len(out)
    return out, rep


def merge_app_events(existing: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Append `new` to `existing`, keeping the first copy of each event_id.

    Returns the merged table and the number of new rows actually added, so importing the
    same export twice adds nothing.
    """
    merged = pd.concat([existing, new], ignore_index=True)
    merged = merged.drop_duplicates("event_id", keep="first")
    merged = _typed(merged).sort_values("event_id").reset_index(drop=True)
    return merged, len(merged) - len(existing)


def app_events_path(paths: ProjectPaths) -> Path:
    return paths.data_processed / "app_events.parquet"


def load_app_events(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """All imported app events, or an empty table if nothing was imported yet."""
    path = app_events_path(paths or get_paths())
    return _typed(pd.read_parquet(path)) if path.is_file() else empty_app_events()


def import_export(
    export_path: Path, paths: ProjectPaths, *, as_of: pd.Timestamp | None = None
) -> dict:
    """Clean an export and append it to processed/app_events.parquet (atomic, idempotent)."""
    catalog = paths.data_processed / "restaurants.parquet"
    valid = (
        set(pd.read_parquet(catalog, columns=["business_id"])["business_id"])
        if catalog.is_file()
        else None
    )
    if valid is None:
        log.warning("restaurants.parquet not found: business IDs are not checked")
    as_of = as_of if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    new, rep = clean_app_events(read_export(export_path), valid, as_of=as_of)

    from hungrezy_ml.data.validation import validate  # local: avoids an import cycle

    validate("app_events", new)
    merged, added = merge_app_events(load_app_events(paths), new)
    out = app_events_path(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out)
    return {
        "cleaning": asdict(rep),
        "added": added,
        "already_present": rep.rows_out - added,
        "total": len(merged),
        "catalog_checked": valid is not None,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Import app interactions exported by HUNGREZY-B.")
    p.add_argument("export", type=Path)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = import_export(a.export, get_paths().ensure())
    print(json.dumps(result, indent=2))
    return 2 if result["cleaning"]["dropped"].get("malformed_json") else 0


if __name__ == "__main__":
    raise SystemExit(main())
