"""Why was this restaurant recommended? Faithful explanations, not invented ones.

1. Collaborative part: an exact decomposition of the ALS score (Hu, Koren & Volinsky
   2008, section 5). For user u, ALS solves the ridge problem
       x_u = W_u Y^T C_u p_u,    W_u = (Y^T C_u Y + lambda I)^(-1)
   where the sum Y^T C_u p_u runs over the items j the user interacted with, so
       s_ui = y_i^T x_u = sum_j  c_uj * (y_i^T W_u y_j)
   Each term is the contribution of past item j to the score of item i. The terms add
   up to the score EXACTLY, so "because you liked X" names the places that really drove
   the recommendation. Contributions can be negative (j pulls i down). W_u is the user's
   own similarity metric: two items count as similar *for this user* given everything
   else they liked.
   Cost: one f x f solve per explanation, O(n_u f^2 + f^3).

2. Other reasons come from the same signals the engine blends: shared cuisines (content
   model), distance, the hour-of-day profile, overall quality (Bayesian rating), and
   review aspects ("people praise the service") when sentiment profiles exist.
   Each reason carries its evidence, so a client can show or drop it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hungrezy_ml.recsys.mf import ALSRecommender


@dataclass(frozen=True)
class Contribution:
    item: int
    contribution: float
    strength: float  # r_uj, the input value for the past item


def als_contributions(
    als: ALSRecommender, items: np.ndarray, values: np.ndarray, target: int
) -> tuple[float, list[Contribution]]:
    """Score of `target` for a user with history (items, values), split per past item.

    Works for a trained user (their row of the training matrix) and for a folded-in user
    (the same solve as ALSRecommender.fold_in), so it explains both serving paths.
    Returns (score, contributions sorted by contribution, largest first).
    """
    als._check_fitted()
    items = np.asarray(items, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if items.size == 0:
        return 0.0, []
    y = als.item_factors_
    yj = y[items]
    conf = 1.0 + als.alpha * values
    a = y.T @ y + (yj.T * (conf - 1.0)) @ yj + als.reg * np.eye(y.shape[1])
    # Solve A z = y_i once instead of inverting A: z = W_u y_i (A is symmetric).
    z = np.linalg.solve(a, y[target])
    contrib = conf * (yj @ z)
    order = np.argsort(-contrib, kind="stable")
    parts = [Contribution(int(items[k]), float(contrib[k]), float(values[k])) for k in order]
    return float(contrib.sum()), parts


def user_history(als: ALSRecommender, user: int) -> tuple[np.ndarray, np.ndarray]:
    row = als.train_[user]
    return row.indices.copy(), row.data.copy()


ASPECT_PHRASES = {
    "food": "the food",
    "service": "the service",
    "value": "the value for money",
    "ambience": "the atmosphere",
    "wait": "short waits",
}

ASPECT_MIN_MENTIONS = 3
ASPECT_MARGIN = 0.1  # above the catalogue's mean for that aspect


def aspect_means(sentiment: pd.DataFrame) -> dict[str, float]:
    """Mention-weighted mean score per aspect over the catalogue."""
    out = {}
    for a in ASPECT_PHRASES:
        s, n = sentiment.get(f"{a}_score"), sentiment.get(f"{a}_n")
        if s is None or n is None or n.sum() == 0:
            continue
        ok = s.notna()
        out[a] = float((s[ok] * n[ok]).sum() / n[ok].sum())
    return out


def aspect_highlights(row: pd.Series, means: dict[str, float]) -> list[tuple[str, float, int]]:
    """Aspects reviewers praise clearly more than usual: (aspect, score, mentions)."""
    found = []
    for a, mu in means.items():
        score, n = row.get(f"{a}_score"), row.get(f"{a}_n", 0)
        if score is None or pd.isna(score) or n < ASPECT_MIN_MENTIONS:
            continue
        if score >= mu + ASPECT_MARGIN:
            found.append((a, float(score), int(n)))
    return sorted(found, key=lambda x: -x[1])
