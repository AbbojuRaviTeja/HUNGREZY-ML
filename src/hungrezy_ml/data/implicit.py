"""Implicit feedback: Yelp tips and check-ins.

Explicit feedback is a stated opinion: a star rating, with a written review. It lives in
`reviews` / `interactions`. Implicit feedback is behaviour from which interest is only
inferred. Two Yelp files carry it, and they are not alike:

- Tips (user_id, business_id, date): a short note a user left about a place. A per-user,
  per-item signal of engagement, but with no polarity: "avoid the fries" is still a tip.
- Check-ins (business_id, timestamps): visits counted per *business*, with NO user_id.
  So check-ins can never be user-item feedback. They are an item-level popularity and
  time-of-day signal only.

Neither file contains impressions (what a user was shown). An absent tip, review or
check-in therefore means "no observed behaviour", never "disliked". Missing pairs must
not be treated as negatives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hungrezy_ml.data.clean import YELP_FOUNDED, CleaningReport
from hungrezy_ml.data.yelp_schema import YELP_DATETIME_FORMAT

IMPLICIT_EVENT_TYPES = ("tip",)
"""Event types from Yelp. The backend adds app events (view, click, save) later."""


# ---------------------------------------------------------------- check-ins


def _empty_checkins() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "business_id": pd.Series(dtype="str"),
            "checkin_ts": pd.Series(dtype="datetime64[ms]"),
        }
    )


def clean_checkins(
    df: pd.DataFrame,
    valid_business_ids: set[str] | pd.Index,
    *,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Explode the comma-separated `date` column into one row per check-in event.

    The report counts *events*, not businesses. Events of businesses outside the catalog
    are counted (with str.count, which is cheap) without being exploded, so memory stays
    proportional to the restaurants we keep.
    """
    dates = df["date"].fillna("")
    n_events = dates.map(lambda s: 0 if not s.strip() else s.count(",") + 1)
    rep = CleaningReport("checkins", rows_in=int(n_events.sum()))

    keep_biz = df["business_id"].notna() & df["business_id"].isin(valid_business_ids)
    rep.dropped["business_not_kept"] = int(n_events[~keep_biz].sum())
    df = df.loc[keep_biz]
    if df.empty:
        rep.rows_out = 0
        return _empty_checkins(), rep

    s = df.set_index("business_id")["date"].fillna("").str.split(",").explode().str.strip()
    s = s[s != ""]
    ts = pd.to_datetime(s, format=YELP_DATETIME_FORMAT, errors="coerce")
    events = pd.DataFrame({"business_id": ts.index, "checkin_ts": ts.to_numpy()})

    events = rep.drop(events, events["checkin_ts"].isna(), "unparseable_timestamp")
    events = rep.drop(events, events["checkin_ts"] < YELP_FOUNDED, "date_before_yelp")
    if as_of is not None:
        events = rep.drop(events, events["checkin_ts"] > as_of, "date_after_snapshot")
    events = rep.drop(events, events.duplicated(["business_id", "checkin_ts"]), "duplicate_checkin")

    out = (
        events.astype({"business_id": "str", "checkin_ts": "datetime64[ms]"})
        .sort_values(["business_id", "checkin_ts"], kind="stable")
        .reset_index(drop=True)
    )
    rep.rows_out = len(out)
    return out, rep


def merge_reports(table: str, reports: list[CleaningReport]) -> CleaningReport:
    """Combine reports from several chunks of the same table."""
    merged = CleaningReport(table)
    for r in reports:
        merged.rows_in += r.rows_in
        merged.rows_out += r.rows_out
        for rule, n in r.dropped.items():
            merged.dropped[rule] = merged.dropped.get(rule, 0) + n
    return merged


# ---------------------------------------------------------------- tips


def clean_tips(
    df: pd.DataFrame,
    valid_business_ids: set[str] | pd.Index,
    *,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean tip rows. Text is not kept: it is unused here and is most of the file size."""
    rep = CleaningReport("tips", rows_in=len(df))
    key_null = df[["user_id", "business_id", "date"]].isna().any(axis=1)
    df = rep.drop(df, key_null, "null_key_field")
    df = rep.drop(df, df["date"] < YELP_FOUNDED, "date_before_yelp")
    if as_of is not None:
        df = rep.drop(df, df["date"] > as_of, "date_after_snapshot")
    df = rep.drop(df, ~df["business_id"].isin(valid_business_ids), "business_not_kept")
    # Tips have no ID; the same user, place and second is the same tip written twice.
    df = rep.drop(df, df.duplicated(["user_id", "business_id", "date"]), "duplicate_tip")

    compliments = df.get("compliment_count", 0)
    out = pd.DataFrame(
        {
            "user_id": df["user_id"].astype("str"),
            "business_id": df["business_id"].astype("str"),
            "tip_ts": df["date"].astype("datetime64[ms]"),
            "compliment_count": pd.Series(compliments, index=df.index)
            .fillna(0)
            .clip(lower=0)
            .astype("int32"),
        }
    ).reset_index(drop=True)
    rep.rows_out = len(out)
    return out, rep


def build_implicit_events(tips: pd.DataFrame) -> pd.DataFrame:
    """Implicit user-item events in one long table: one row per observed behaviour.

    Unlike `interactions` (one row per pair, holding the latest rating), events are kept
    individually: repetition and recency are the signal for implicit feedback, and how
    to weight them is a modelling decision, not a cleaning one.
    """
    out = pd.DataFrame(
        {
            "user_id": tips["user_id"].astype("str"),
            "business_id": tips["business_id"].astype("str"),
            "event_type": pd.Categorical(["tip"] * len(tips), categories=IMPLICIT_EVENT_TYPES),
            "event_ts": tips["tip_ts"].astype("datetime64[ms]"),
            "source": pd.Categorical(["yelp"] * len(tips), categories=["yelp", "app"]),
        }
    )
    return out.sort_values(["user_id", "event_ts", "business_id"], kind="stable").reset_index(
        drop=True
    )


# ---------------------------------------------------------------- stable keys


def assign_keys(df: pd.DataFrame, id_col: str, key_col: str) -> pd.DataFrame:
    """Add a contiguous int32 surrogate key, ordered by the string ID.

    Sorting makes the key deterministic: the same input always gives the same keys,
    whatever the row order. The string ID stays the canonical key across systems (the
    backend stores it as Restaurant.yelpBusinessId); the int key is for compact joins.
    Model matrix indices are still fitted on the training split with `IdEncoder`.
    """
    out = df.sort_values(id_col, kind="stable").reset_index(drop=True)
    return out.assign(**{key_col: np.arange(len(out), dtype="int32")})
