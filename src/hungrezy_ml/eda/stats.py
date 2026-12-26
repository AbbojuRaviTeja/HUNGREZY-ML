"""EDA statistics on the processed tables. Pure functions: DataFrames in, DataFrames/dicts out.

Key quantities for a recommender:

* Density  = |R| / (|U| * |I|), the fraction of the user-item matrix that is observed.
  Sparsity = 1 - density. Yelp-style data is usually far above 99.9% sparse, which is why
  neighbourhood methods need shrinkage and matrix factorisation needs regularisation.
* Gini coefficient of item popularity, G in [0, 1]: 0 = every item equally popular,
  values near 1 = a few items get almost all interactions (long tail). A high G warns that
  a popularity baseline will be hard to beat on accuracy and that coverage must be watched.
  For sorted counts x_1 <= ... <= x_n:  G = sum_i (2i - n - 1) x_i / (n * sum_i x_i).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def gini(values: np.ndarray | pd.Series) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    if (x < 0).any():
        raise ValueError("gini is defined for non-negative values only")
    n = x.size
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * x).sum() / (n * x.sum()))


def sparsity(inter: pd.DataFrame) -> dict[str, float]:
    n_u, n_i, n_r = inter["user_id"].nunique(), inter["business_id"].nunique(), len(inter)
    density = n_r / (n_u * n_i) if n_u and n_i else 0.0
    return {
        "n_users": n_u,
        "n_items": n_i,
        "n_interactions": n_r,
        "density": density,
        "sparsity": 1.0 - density,
    }


def rating_distribution(inter: pd.DataFrame, col: str = "rating") -> pd.DataFrame:
    counts = inter[col].value_counts().reindex(range(1, 6), fill_value=0)
    return pd.DataFrame({"count": counts, "share": counts / max(counts.sum(), 1)}).rename_axis(
        "stars"
    )


def activity_summary(inter: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of interactions per user and per item (the long-tail shape)."""
    q = [0.25, 0.5, 0.75, 0.9, 0.99]
    per_user = inter.groupby("user_id").size()
    per_item = inter.groupby("business_id").size()
    return pd.DataFrame(
        {
            "per_user": [per_user.mean(), *per_user.quantile(q), per_user.max()],
            "per_item": [per_item.mean(), *per_item.quantile(q), per_item.max()],
        },
        index=["mean", *[f"p{int(x * 100)}" for x in q], "max"],
    )


def long_tail(inter: pd.DataFrame, head_share: float = 0.2) -> dict[str, float]:
    """Share of interactions that go to the most popular `head_share` of items."""
    counts = inter.groupby("business_id").size().sort_values(ascending=False)
    k = max(1, int(np.ceil(len(counts) * head_share)))
    return {
        "head_item_share": head_share,
        "interaction_share_of_head": float(counts.iloc[:k].sum() / max(counts.sum(), 1)),
        "item_popularity_gini": gini(counts.to_numpy()),
        "items_with_1_interaction": int((counts == 1).sum()),
    }


def top_cuisines(restaurants: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    s = restaurants["cuisines"].explode().dropna()
    return s.value_counts().head(n).rename_axis("cuisine").reset_index(name="restaurants")


def most_active_users(inter: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    g = inter.groupby("user_id").agg(
        interactions=("business_id", "size"), mean_rating=("rating", "mean")
    )
    return g.sort_values("interactions", ascending=False).head(n).reset_index()


def most_reviewed_restaurants(
    inter: pd.DataFrame, restaurants: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    g = inter.groupby("business_id").agg(
        interactions=("user_id", "size"), mean_rating=("rating", "mean")
    )
    top = g.sort_values("interactions", ascending=False).head(n).reset_index()
    return top.merge(restaurants[["business_id", "name", "city", "state"]], how="left")


def user_rating_patterns(inter: pd.DataFrame, min_ratings: int = 5) -> pd.DataFrame:
    """Per-user mean and spread of ratings, for users with enough ratings to be meaningful.

    Users with a low std ("always gives 5") carry little preference signal. That motivates
    mean-centring in user-KNN and user biases in matrix factorisation.
    """
    g = inter.groupby("user_id")["rating"].agg(["count", "mean", "std"])
    return g.loc[g["count"] >= min_ratings]


def geographic_distribution(restaurants: pd.DataFrame, n: int = 20) -> dict[str, pd.DataFrame]:
    by_state = restaurants["state"].value_counts().rename_axis("state").reset_index(name="n")
    by_city = (
        restaurants.groupby(["city", "state"]).size().sort_values(ascending=False).head(n)
    ).reset_index(name="n")
    return {"by_state": by_state, "by_city": by_city}


def interactions_per_year(inter: pd.DataFrame) -> pd.Series:
    return inter.groupby(inter["first_ts"].dt.year).size().rename("interactions")
