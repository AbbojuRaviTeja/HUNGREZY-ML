"""Phase 2 pipeline: interim Parquet -> cleaned, validated, processed Parquet.

Run:  uv run python -m hungrezy_ml.data.pipeline [--sample 10000]

Outputs in <data>/processed/: restaurants, reviews (no text), interactions and users
Parquet files, plus cleaning_report.json (rows dropped per rule, validation result).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from hungrezy_ml import __version__
from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.clean import (
    build_interactions,
    clean_businesses,
    clean_reviews,
    clean_users,
)
from hungrezy_ml.data.loaders import load_entity
from hungrezy_ml.data.validation import referential_integrity, validate

log = logging.getLogger(__name__)

REVIEW_COLUMNS = ["review_id", "user_id", "business_id", "stars", "useful", "funny", "cool", "date"]
USER_COLUMNS = ["user_id", "review_count", "yelping_since", "average_stars", "fans", "elite"]


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def run_pipeline(paths: ProjectPaths, *, sample: int | None = None) -> dict:
    out_dir = paths.data_processed
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".sample{sample}" if sample else ""

    biz_raw = load_entity("business", sample=sample, paths=paths)
    restaurants, rep_b = clean_businesses(biz_raw)
    del biz_raw
    log.info("restaurants: %d -> %d", rep_b.rows_in, rep_b.rows_out)

    # Push the restaurant filter down to Parquet so non-restaurant reviews are never loaded.
    ids = restaurants["business_id"].tolist()
    rev_raw = load_entity(
        "review",
        sample=sample,
        paths=paths,
        columns=REVIEW_COLUMNS,
        filters=[("business_id", "in", ids)] if ids else None,
    )
    as_of = rev_raw["date"].max() if len(rev_raw) else None
    reviews, rep_r = clean_reviews(rev_raw, set(ids), as_of=as_of)
    del rev_raw
    log.info("reviews: %d -> %d", rep_r.rows_in, rep_r.rows_out)

    interactions = build_interactions(reviews)
    user_ids = interactions["user_id"].unique().tolist()
    users_raw = load_entity(
        "user",
        sample=sample,
        paths=paths,
        columns=USER_COLUMNS,
        filters=[("user_id", "in", user_ids)] if user_ids else None,
    )
    users, rep_u = clean_users(users_raw, set(user_ids))
    del users_raw

    # Yelp's user file can miss users who do appear in reviews. Keep their interactions
    # (they are real behaviour) and add a placeholder row with no profile data.
    missing = sorted(set(user_ids) - set(users["user_id"]))
    if missing:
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
        users = pd.concat([users, filler], ignore_index=True)

    tables = {
        "restaurants": restaurants,
        "reviews": reviews,
        "interactions": interactions,
        "users": users,
    }
    for name, df in tables.items():
        validate(name, df)
    problems = referential_integrity(restaurants, interactions, users)
    if problems:
        raise ValueError("referential integrity failed: " + "; ".join(problems))

    for name, df in tables.items():
        _write(df, out_dir / f"{name}{suffix}.parquet")

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "package_version": __version__,
        "sample": sample,
        "snapshot_date": str(as_of) if as_of is not None else None,
        "cleaning": [asdict(r) for r in (rep_b, rep_r, rep_u)],
        "users_without_profile": len(missing),
        "rows": {k: len(v) for k, v in tables.items()},
        "validation": "passed",
    }
    (out_dir / f"cleaning_report{suffix}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def load_processed(
    name: str,
    *,
    sample: int | None = None,
    paths: ProjectPaths | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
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
