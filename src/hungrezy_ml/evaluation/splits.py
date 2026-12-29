"""Chronological train / validation / test splits.

Why chronological: in production we predict the future from the past. A random split lets
the model train on a user's 2021 reviews and get "tested" on their 2018 reviews, which
leaks future taste and inflates every metric.

Global time split: pick cutoffs t1 < t2 from the quantiles of the interaction timestamps.
    train = [.., t1),  validation = [t1, t2),  test = [t2, ..)
Everything fitted (ID encoding, k-core, popularity, models) uses train only. Validation
picks hyperparameters. Test is touched once, for the final comparison.

Users and items that first appear after t1 are COLD for the model: collaborative methods
cannot score them. They are split out and reported separately, not silently dropped, so
cold-start quality is measured too.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from hungrezy_ml.data.filters import k_core


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    t1: pd.Timestamp
    t2: pd.Timestamp

    def summary(self) -> dict:
        return {
            "t1": str(self.t1),
            "t2": str(self.t2),
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
        }


def temporal_split(
    interactions: pd.DataFrame,
    *,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    time_col: str = "first_ts",
) -> TemporalSplit:
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("fractions must be in (0, 1) and sum to < 1")
    if interactions.empty:
        raise ValueError("no interactions to split")
    ts = interactions[time_col]
    t1 = ts.quantile(1 - val_frac - test_frac, interpolation="lower")
    t2 = ts.quantile(1 - test_frac, interpolation="lower")
    if t1 >= t2:
        raise ValueError("timestamps too coarse for these fractions (t1 >= t2)")
    return TemporalSplit(
        train=interactions[ts < t1].reset_index(drop=True),
        val=interactions[(ts >= t1) & (ts < t2)].reset_index(drop=True),
        test=interactions[ts >= t2].reset_index(drop=True),
        t1=t1,
        t2=t2,
    )


def per_user_temporal_split(
    interactions: pd.DataFrame,
    *,
    val_n: int = 1,
    test_n: int = 1,
    min_train: int = 1,
    user_col: str = "user_id",
    time_col: str = "first_ts",
) -> TemporalSplit:
    """Leave-last-out per user: each user's last `test_n` interactions are test, the
    `val_n` before them validation, the rest train. Users with fewer than
    min_train + val_n + test_n interactions stay entirely in train.

    Every user is evaluated (good for per-user metrics), and each user's own timeline is
    respected. But the cutoffs differ per user, so GLOBAL time is not respected: one
    user's training data can be later than another user's test data. Popularity and
    co-occurrence models then learn from the future (see `future_leakage`). t1 / t2
    are reported as the earliest validation and test timestamps.
    """
    if val_n < 0 or test_n < 1 or min_train < 1:
        raise ValueError("need val_n >= 0, test_n >= 1 and min_train >= 1")
    if interactions.empty:
        raise ValueError("no interactions to split")
    df = interactions.sort_values([user_col, time_col], kind="stable").reset_index(drop=True)
    size = df.groupby(user_col)[time_col].transform("size")
    # position from the END of each user's timeline: 0 = last interaction
    from_end = df.groupby(user_col).cumcount(ascending=False)
    eligible = size >= min_train + val_n + test_n
    is_test = eligible & (from_end < test_n)
    is_val = eligible & (from_end >= test_n) & (from_end < test_n + val_n)
    train, val, test = df[~is_test & ~is_val], df[is_val], df[is_test]
    if test.empty:
        raise ValueError("no user has enough interactions for a per-user split")
    t1 = val[time_col].min() if not val.empty else test[time_col].min()
    return TemporalSplit(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
        t1=t1,
        t2=test[time_col].min(),
    )


def future_leakage(split: TemporalSplit, time_col: str = "first_ts") -> dict[str, float]:
    """How much of TRAIN happens after evaluation has started.

    share_after_test_start: train rows later than the earliest test row (0 for a global split)
    share_after_median_test: train rows later than the median test timestamp
    """
    tr = split.train[time_col]
    te = split.test[time_col]
    if tr.empty or te.empty:
        return {"share_after_test_start": 0.0, "share_after_median_test": 0.0}
    return {
        "share_after_test_start": float((tr > te.min()).mean()),
        "share_after_median_test": float((tr > te.median()).mean()),
    }


@dataclass
class EvalPartition:
    warm: pd.DataFrame  # user and item both known in train: CF can score these
    cold_user: pd.DataFrame  # user unseen in train (item known)
    cold_item: pd.DataFrame  # item unseen in train


def partition_by_coldness(
    target: pd.DataFrame,
    train: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "business_id",
) -> EvalPartition:
    known_u = target[user_col].isin(train[user_col])
    known_i = target[item_col].isin(train[item_col])
    return EvalPartition(
        warm=target[known_u & known_i].reset_index(drop=True),
        cold_user=target[~known_u & known_i].reset_index(drop=True),
        cold_item=target[~known_i].reset_index(drop=True),
    )


def filter_train(train: pd.DataFrame, *, min_user: int, min_item: int) -> pd.DataFrame:
    """k-core on the TRAINING split only (see data/filters.py for why)."""
    if min_user <= 1 and min_item <= 1:
        return train
    return k_core(train, min_user=max(min_user, 1), min_item=max(min_item, 1))
