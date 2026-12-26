"""Phase 2 pipeline: interim Parquet -> cleaned, validated, processed Parquet.

Run:  uv run python -m hungrezy_ml.data.pipeline [--sample 10000]

Outputs in <data>/processed/ (see docs/data_dictionary.md for every column):

  restaurants.parquet      catalog, one row per restaurant
  users.parquet            users with any kept activity (review or tip)
  reviews.parquet          explicit feedback, one row per review (no text)
  interactions.parquet     explicit feedback, one row per (user, restaurant)
  tips.parquet             cleaned tips (no text)
  implicit_events.parquet  implicit feedback, one row per event
  checkins.parquet         restaurant-level visits (Yelp check-ins carry no user)
  restaurants_catalog.jsonl  the catalog for the HUNGREZY-B backend import
  cleaning_report.json     rows dropped per rule, validation result
  quality_report.json/.md  column profiles and dataset statistics

The raw JSON and the interim Parquet are only ever read, never modified. Every output is
written to a temporary file and renamed, so a crash never leaves a half-written file.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from hungrezy_ml import __version__
from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.clean import (
    CleaningReport,
    build_interactions,
    clean_businesses,
    clean_reviews,
    clean_users,
)
from hungrezy_ml.data.export import export_catalog
from hungrezy_ml.data.implicit import (
    assign_keys,
    build_implicit_events,
    clean_checkins,
    clean_tips,
    merge_reports,
)
from hungrezy_ml.data.loaders import entity_path, load_entity
from hungrezy_ml.data.quality import build_quality_report, write_quality_report
from hungrezy_ml.data.validation import cross_table_problems, validate

log = logging.getLogger(__name__)

REVIEW_COLUMNS = ["review_id", "user_id", "business_id", "stars", "useful", "funny", "cool", "date"]
USER_COLUMNS = ["user_id", "review_count", "yelping_since", "average_stars", "fans", "elite"]
TIP_COLUMNS = ["user_id", "business_id", "date", "compliment_count"]
CHECKIN_BATCH_ROWS = 20_000

PROCESSED_TABLES = (
    "restaurants",
    "users",
    "reviews",
    "interactions",
    "tips",
    "implicit_events",
    "checkins",
)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def _has(entity: str, paths: ProjectPaths, sample: int | None) -> bool:
    return entity_path(entity, sample=sample, paths=paths).is_file()


def _load_tips(
    paths: ProjectPaths, sample: int | None, ids: list[str], as_of: pd.Timestamp | None
) -> tuple[pd.DataFrame, CleaningReport]:
    raw = load_entity(
        "tip",
        sample=sample,
        paths=paths,
        columns=TIP_COLUMNS,
        filters=[("business_id", "in", ids)] if ids else None,
    )
    tips, rep = clean_tips(raw, set(ids), as_of=as_of)
    # Filtered rows never left the Parquet file, so the report starts at what was read.
    return tips, rep


def _load_checkins(
    paths: ProjectPaths, sample: int | None, ids: set[str], as_of: pd.Timestamp | None
) -> tuple[pd.DataFrame, CleaningReport]:
    """Stream the check-in file in batches: each row's timestamp string can be very long,
    and exploding all of them at once would multiply memory use."""
    pf = pq.ParquetFile(entity_path("checkin", sample=sample, paths=paths))
    parts, reports = [], []
    for batch in pf.iter_batches(batch_size=CHECKIN_BATCH_ROWS, columns=["business_id", "date"]):
        events, rep = clean_checkins(batch.to_pandas(), ids, as_of=as_of)
        parts.append(events)
        reports.append(rep)
    merged = merge_reports("checkins", reports)
    checkins = (
        pd.concat(parts, ignore_index=True)
        if parts
        else clean_checkins(pd.DataFrame({"business_id": [], "date": []}), ids)[0]
    )
    # A business split across two batches could repeat an event; dedupe once more.
    dup = checkins.duplicated(["business_id", "checkin_ts"])
    checkins = merged.drop(checkins, dup, "duplicate_checkin").reset_index(drop=True)
    merged.rows_out = len(checkins)
    return checkins, merged


def _users_with_filler(users: pd.DataFrame, active_ids: list[str]) -> tuple[pd.DataFrame, int]:
    """Yelp's user file can miss users who do appear in reviews or tips. Keep their
    activity (it is real behaviour) and add a placeholder row with no profile data."""
    missing = sorted(set(active_ids) - set(users["user_id"]))
    if not missing:
        return users, 0
    filler = (
        pd.DataFrame({"user_id": missing})
        .assign(
            yelping_since=pd.NaT,
            yelp_review_count=0,
            yelp_average_stars=float("nan"),
            fans=0,
            n_elite_years=0,
        )
        .astype(users.dtypes.to_dict())
    )
    return pd.concat([users, filler], ignore_index=True), len(missing)


def run_pipeline(paths: ProjectPaths, *, sample: int | None = None) -> dict:
    out_dir = paths.data_processed
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".sample{sample}" if sample else ""
    missing_sources = [e for e in ("tip", "checkin") if not _has(e, paths, sample)]
    for e in missing_sources:
        log.warning("interim %s file not found; writing an empty %s table", e, e)

    biz_raw = load_entity("business", sample=sample, paths=paths)
    restaurants, rep_b = clean_businesses(biz_raw)
    del biz_raw
    restaurants = assign_keys(restaurants, "business_id", "restaurant_key")
    log.info("restaurants: %d -> %d", rep_b.rows_in, rep_b.rows_out)

    # Push the restaurant filter down to Parquet so non-restaurant rows are never loaded.
    ids = restaurants["business_id"].tolist()
    id_set = set(ids)
    rev_raw = load_entity(
        "review",
        sample=sample,
        paths=paths,
        columns=REVIEW_COLUMNS,
        filters=[("business_id", "in", ids)] if ids else None,
    )
    as_of = rev_raw["date"].max() if len(rev_raw) else None
    reviews, rep_r = clean_reviews(rev_raw, id_set, as_of=as_of)
    del rev_raw
    log.info("reviews: %d -> %d", rep_r.rows_in, rep_r.rows_out)
    interactions = build_interactions(reviews)

    if "tip" in missing_sources:
        tips, rep_t = clean_tips(
            pd.DataFrame(columns=TIP_COLUMNS).astype({"date": "datetime64[ms]"}), id_set
        )
    else:
        tips, rep_t = _load_tips(paths, sample, ids, as_of)
    implicit_events = build_implicit_events(tips)
    log.info("tips: %d -> %d", rep_t.rows_in, rep_t.rows_out)

    if "checkin" in missing_sources:
        checkins, rep_c = clean_checkins(pd.DataFrame({"business_id": [], "date": []}), id_set)
    else:
        checkins, rep_c = _load_checkins(paths, sample, id_set, as_of)
    log.info("check-in events: %d -> %d", rep_c.rows_in, rep_c.rows_out)

    active_ids = sorted(set(interactions["user_id"]) | set(tips["user_id"]))
    users_raw = load_entity(
        "user",
        sample=sample,
        paths=paths,
        columns=USER_COLUMNS,
        filters=[("user_id", "in", active_ids)] if active_ids else None,
    )
    users, rep_u = clean_users(users_raw, set(active_ids))
    del users_raw
    users, n_filler = _users_with_filler(users, active_ids)
    users = assign_keys(users, "user_id", "user_key")

    tables = {
        "restaurants": restaurants,
        "users": users,
        "reviews": reviews,
        "interactions": interactions,
        "tips": tips,
        "implicit_events": implicit_events,
        "checkins": checkins,
    }
    for name, df in tables.items():
        validate(name, df)
    problems = cross_table_problems(tables)
    if problems:
        raise ValueError("referential integrity failed: " + "; ".join(problems))

    for name, df in tables.items():
        _write(df, out_dir / f"{name}{suffix}.parquet")
    export_catalog(restaurants, out_dir / f"restaurants_catalog{suffix}.jsonl")

    cleaning = [asdict(r) for r in (rep_b, rep_r, rep_u, rep_t, rep_c)]
    snapshot = str(as_of) if as_of is not None else None
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "package_version": __version__,
        "sample": sample,
        "snapshot_date": snapshot,
        "missing_sources": missing_sources,
        "cleaning": cleaning,
        "users_without_profile": n_filler,
        "rows": {k: len(v) for k, v in tables.items()},
        "validation": "passed",
    }
    (out_dir / f"cleaning_report{suffix}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_quality_report(
        build_quality_report(
            tables, cleaning, snapshot_date=snapshot, missing_sources=missing_sources
        ),
        out_dir,
        suffix,
    )
    return report


def load_processed(
    name: str,
    *,
    sample: int | None = None,
    paths: ProjectPaths | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    if name not in PROCESSED_TABLES:
        raise ValueError(f"Unknown processed table {name!r}; expected one of {PROCESSED_TABLES}")
    paths = paths or get_paths()
    suffix = f".sample{sample}" if sample else ""
    path = paths.data_processed / f"{name}{suffix}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: uv run python -m hungrezy_ml.data.pipeline"
        )
    return pd.read_parquet(path, columns=columns)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clean and validate the ingested Yelp data.")
    p.add_argument("--sample", type=int, help="use the <entity>.sample<N>.parquet files")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run_pipeline(get_paths().ensure(), sample=args.sample)
    log.info("rows: %s", report["rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
