"""Activity filters and ID encoding.

Apply `k_core` to the TRAINING split only. Over the full history it would decide who is
kept using reviews from the future (leakage) and would inflate offline metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def k_core(
    interactions: pd.DataFrame,
    *,
    min_user: int,
    min_item: int,
    user_col: str = "user_id",
    item_col: str = "business_id",
    max_iter: int = 100,
) -> pd.DataFrame:
    """Keep the largest subset where every user has >= min_user and every item >= min_item rows.

    Removing a sparse item can push a user below the threshold (and the other way round),
    so we repeat until nothing changes. Each pass is O(n); it converges because rows only
    ever get removed.
    """
    if min_user < 1 or min_item < 1:
        raise ValueError("thresholds must be >= 1")
    df = interactions
    for _ in range(max_iter):
        n = len(df)
        uc = df[user_col].map(df[user_col].value_counts())
        ic = df[item_col].map(df[item_col].value_counts())
        df = df.loc[(uc >= min_user) & (ic >= min_item)]
        if len(df) == n:
            return df.reset_index(drop=True)
    raise RuntimeError(f"k_core did not converge in {max_iter} iterations")


@dataclass(frozen=True)
class IdEncoder:
    """Maps string IDs to contiguous int32 indices (matrix rows/columns) and back."""

    user_ids: pd.Index
    item_ids: pd.Index

    @classmethod
    def fit(cls, interactions: pd.DataFrame, user_col="user_id", item_col="business_id"):
        # Sorted, so the mapping is deterministic regardless of row order.
        return cls(
            user_ids=pd.Index(sorted(interactions[user_col].unique()), name=user_col),
            item_ids=pd.Index(sorted(interactions[item_col].unique()), name=item_col),
        )

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def transform(
        self,
        df: pd.DataFrame,
        user_col="user_id",
        item_col="business_id",
        drop_unknown: bool = True,
    ) -> pd.DataFrame:
        """Add user_idx/item_idx. Unknown IDs (cold users/items) get -1, or are dropped."""
        u = self.user_ids.get_indexer(df[user_col])
        i = self.item_ids.get_indexer(df[item_col])
        out = df.assign(user_idx=u.astype("int32"), item_idx=i.astype("int32"))
        if drop_unknown:
            out = out.loc[(u >= 0) & (i >= 0)].reset_index(drop=True)
        return out
