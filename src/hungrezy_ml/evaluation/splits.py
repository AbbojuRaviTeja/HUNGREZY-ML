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
