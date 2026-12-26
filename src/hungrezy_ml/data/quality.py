"""Data quality report and dataset statistics for the processed tables.

`profile_table` describes every column (type, nulls, distinct values, range).
`dataset_statistics` gives the numbers that matter for recommendation:

    density  = |interactions| / (|users| * |items|)

the fraction of the user-item matrix that is observed. Yelp restaurant data is typically
well under 0.1% dense, which is why neighbourhood and factorisation methods (not a dense
matrix) are used, and why long-tail users and items need care.

Per-user and per-item activity is summarised with quantiles (not just the mean) because
these counts are heavy-tailed: a few users write thousands of reviews, most write one.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def _jsonable(v: Any) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, pd.Timestamp | datetime):
        return None if pd.isna(v) else v.isoformat()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def profile_column(s: pd.Series) -> dict[str, Any]:
    n = len(s)
    nulls = int(s.isna().sum())
    out: dict[str, Any] = {
        "dtype": str(s.dtype),
        "null_count": nulls,
        "null_fraction": round(nulls / n, 6) if n else 0.0,
    }
    non_null = s.dropna()
    if non_null.empty:
        return out
    first = non_null.iloc[0]
    if isinstance(first, list | dict | np.ndarray):
        # Unhashable: describe sizes instead of distinct values.
        lengths = non_null.map(len)
        out["length_min"] = _jsonable(lengths.min())
        out["length_mean"] = _jsonable(lengths.mean())
        out["length_max"] = _jsonable(lengths.max())
        out["empty_fraction"] = _jsonable((lengths == 0).mean())
        return out
    out["n_unique"] = int(non_null.nunique())
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        out["min"] = _jsonable(non_null.min())
        out["mean"] = _jsonable(non_null.astype("float64").mean())
        out["max"] = _jsonable(non_null.max())
    elif pd.api.types.is_datetime64_any_dtype(s):
        out["min"] = _jsonable(non_null.min())
        out["max"] = _jsonable(non_null.max())
    return out


def profile_table(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": len(df),
        "columns": {c: profile_column(df[c]) for c in df.columns},
    }


def _quantiles(counts: pd.Series) -> dict[str, Any]:
    if counts.empty:
        return {}
    q = counts.quantile(list(QUANTILES))
    return {f"p{int(k * 100)}": _jsonable(v) for k, v in q.items()} | {
        "mean": _jsonable(counts.mean())
    }


def dataset_statistics(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    inter = tables["interactions"]
    n_users = inter["user_id"].nunique()
    n_items = inter["business_id"].nunique()
    stats: dict[str, Any] = {
        "explicit": {
            "n_interactions": len(inter),
            "n_users": int(n_users),
            "n_items": int(n_items),
            "density": _jsonable(len(inter) / (n_users * n_items)) if n_users and n_items else None,
            "rating_distribution": {
                str(int(k)): int(v) for k, v in inter["rating"].value_counts().sort_index().items()
            },
            "mean_rating": _jsonable(inter["rating"].astype("float64").mean())
            if len(inter)
            else None,
            "repeat_review_pairs": int((inter["n_reviews"] > 1).sum()),
            "interactions_per_user": _quantiles(inter.groupby("user_id").size()),
            "interactions_per_item": _quantiles(inter.groupby("business_id").size()),
            "time_span": {
                "first": _jsonable(inter["first_ts"].min()) if len(inter) else None,
                "last": _jsonable(inter["last_ts"].max()) if len(inter) else None,
            },
        },
        "catalog": {
            "n_restaurants": len(tables["restaurants"]),
            "restaurants_without_explicit_feedback": int(
                (~tables["restaurants"]["business_id"].isin(inter["business_id"])).sum()
            ),
            "open_fraction": _jsonable(tables["restaurants"]["is_open"].mean())
            if len(tables["restaurants"])
            else None,
            "top_cities": {
                str(k): int(v)
                for k, v in tables["restaurants"]["city"].value_counts().head(10).items()
            },
        },
    }
    events = tables.get("implicit_events")
    if events is not None:
        explicit_pairs = set(zip(inter["user_id"], inter["business_id"], strict=True))
        event_pairs = set(zip(events["user_id"], events["business_id"], strict=True))
        stats["implicit"] = {
            "n_events": len(events),
            "events_by_type": {
                str(k): int(v) for k, v in events["event_type"].value_counts().items() if v
            },
            "n_users": int(events["user_id"].nunique()),
            "n_pairs": len(event_pairs),
            # How much the implicit signal adds beyond the explicit one.
            "pairs_without_rating": len(event_pairs - explicit_pairs),
            "users_without_rating": int((~events["user_id"].isin(inter["user_id"])).sum()),
        }
    checkins = tables.get("checkins")
    if checkins is not None:
        per_biz = checkins.groupby("business_id").size()
        stats["checkins"] = {
            "n_events": len(checkins),
            "n_restaurants": int(per_biz.size),
            "per_restaurant": _quantiles(per_biz),
            "by_hour": {
                str(int(h)): int(v)
                for h, v in checkins["checkin_ts"].dt.hour.value_counts().sort_index().items()
            },
        }
    return stats


def build_quality_report(
    tables: dict[str, pd.DataFrame],
    cleaning: list[dict[str, Any]],
    *,
    snapshot_date: str | None,
    missing_sources: list[str],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "snapshot_date": snapshot_date,
        "missing_sources": missing_sources,
        "cleaning": cleaning,
        "tables": {name: profile_table(df) for name, df in tables.items()},
        "statistics": dataset_statistics(tables),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """A short human-readable view of the JSON report."""
    lines = [
        "# HUNGREZY data quality report",
        "",
        f"Created {report['created_at']}; dataset snapshot {report['snapshot_date']}.",
    ]
    if report["missing_sources"]:
        lines.append(f"Missing sources (empty tables): {', '.join(report['missing_sources'])}.")
    lines += [
        "",
        "## Cleaning",
        "",
        "| Table | Rows in | Rows out | Dropped by rule |",
        "|---|---|---|---|",
    ]
    for c in report["cleaning"]:
        dropped = ", ".join(f"{k}: {v}" for k, v in c["dropped"].items() if v) or "none"
        lines.append(f"| {c['table']} | {c['rows_in']:,} | {c['rows_out']:,} | {dropped} |")
    lines += [
        "",
        "## Columns with missing values",
        "",
        "| Table | Column | Null % |",
        "|---|---|---|",
    ]
    for t, prof in report["tables"].items():
        for col, p in prof["columns"].items():
            if p["null_count"]:
                lines.append(f"| {t} | {col} | {p['null_fraction']:.2%} |")
    s = report["statistics"]["explicit"]
    lines += [
        "",
        "## Explicit feedback",
        "",
        f"- {s['n_interactions']:,} (user, restaurant) ratings from {s['n_users']:,} users "
        f"on {s['n_items']:,} restaurants",
        f"- Density: {s['density']}",
        f"- Mean rating: {s['mean_rating']}; distribution: {s['rating_distribution']}",
        f"- Ratings per user: {s['interactions_per_user']}",
        f"- Ratings per restaurant: {s['interactions_per_item']}",
    ]
    if "implicit" in report["statistics"]:
        i = report["statistics"]["implicit"]
        lines += [
            "",
            "## Implicit feedback",
            "",
            f"- {i['n_events']:,} events {i['events_by_type']} from {i['n_users']:,} users",
            f"- {i['pairs_without_rating']:,} (user, restaurant) pairs have a tip but no rating",
        ]
    if "checkins" in report["statistics"]:
        c = report["statistics"]["checkins"]
        lines += [
            "",
            "## Check-ins (restaurant level, no user)",
            "",
            f"- {c['n_events']:,} check-ins at {c['n_restaurants']:,} restaurants",
            f"- Per restaurant: {c['per_restaurant']}",
        ]
    return "\n".join(lines) + "\n"


def write_quality_report(report: dict[str, Any], out_dir: Path, suffix: str = "") -> None:
    (out_dir / f"quality_report{suffix}.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / f"quality_report{suffix}.md").write_text(render_markdown(report), encoding="utf-8")
