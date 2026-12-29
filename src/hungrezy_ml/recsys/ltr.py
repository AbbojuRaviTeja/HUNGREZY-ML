"""Learning-to-rank with LightGBM LambdaRank: the second stage of the hybrid engine.

Setup: for each user u (a "query"), candidates c_1..c_n come from generate_candidates().
Each (u, c) pair gets a feature vector (model scores, ranks, popularity, price and distance
relevance, ...) and a label y = 1 if u interacted with c in the LABEL period.

LambdaRank (Burges 2010): gradient-boosted trees where each pair (i, j) with y_i > y_j
gets a gradient scaled by |delta NDCG_ij|, the change in NDCG if i and j swapped places.
So the model optimises the ranking metric directly, instead of a pointwise loss.

LEAKAGE RULE: the models that produce the features must be fitted ONLY on interactions
before `feature_cutoff`, and labels must come from interactions at or after it.
Otherwise a feature can encode the label ("the user already reviewed this place") and the
offline score is fiction. `build_ltr_frame` enforces this ordering.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender
from hungrezy_ml.recsys.hybrid import normalize_scores


class LeakageError(ValueError):
    pass


def build_ltr_frame(
    models: Mapping[str, Recommender],
    users: np.ndarray,
    candidates: Sequence[np.ndarray],
    *,
    item_features: pd.DataFrame | None = None,
    labels: sp.csr_matrix | None = None,
    feature_cutoff: pd.Timestamp | None = None,
    label_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """One row per (user, candidate): features, plus `label` if labels are given.

    item_features: per-item columns (index = item index), e.g. popularity, stars, price.
    labels: U x I matrix of label-period interactions (positives).
    """
    if labels is not None:
        if feature_cutoff is None or label_start is None:
            raise LeakageError("give feature_cutoff and label_start when building labels")
        if label_start < feature_cutoff:
            raise LeakageError(
                f"label period starts {label_start} before the feature cutoff {feature_cutoff}"
            )
    users = np.asarray(users)
    if len(candidates) != users.size:
        raise ValueError("one candidate array per user")
    lens = np.array([len(c) for c in candidates])
    row_user = np.repeat(users, lens)
    row_item = np.concatenate(candidates) if lens.sum() else np.array([], dtype=np.int64)
    pos = np.repeat(np.arange(users.size), lens)
    frame = pd.DataFrame({"user_idx": row_user, "item_idx": row_item})

    for name, model in models.items():
        raw = model.score(users)
        norm = normalize_scores(raw, "minmax")
        rank = normalize_scores(raw, "rank")
        frame[f"{name}_score"] = norm[pos, row_item]
        frame[f"{name}_rank"] = rank[pos, row_item]

    if item_features is not None:
        feats = item_features.reindex(row_item).reset_index(drop=True)
        frame = pd.concat([frame, feats.add_prefix("item_")], axis=1)
    if labels is not None:
        frame["label"] = np.asarray(labels[row_user, row_item]).ravel() > 0
        frame["label"] = frame["label"].astype(np.int8)
    return frame


class LambdaRankRanker:
    """Thin, reproducible wrapper around lightgbm.LGBMRanker.

    Query groups: LambdaRank compares candidates only WITHIN a query, so every query's rows
    must be contiguous. A query is one recommendation request: by default one user
    (`group_col="user_idx"`); pass a request id column when a user has several requests.
    Labels may be graded (0, 1, 2, ...); LightGBM's default label gain is 2^label - 1, the
    same gain as the exponential DCG used to evaluate.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        seed: int = 0,
        group_col: str = "user_idx",
        eval_at: int = 10,
    ) -> None:
        self.group_col = group_col
        self.eval_at = eval_at
        self.params = {
            "objective": "lambdarank",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": min_child_samples,
            "random_state": seed,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
            "verbose": -1,
        }

    def _groups(self, frame: pd.DataFrame) -> np.ndarray:
        g = frame[self.group_col]
        if not g.is_monotonic_increasing:
            raise ValueError(
                f"frame must be sorted by {self.group_col} (a query's rows must be contiguous)"
            )
        return g.groupby(g, sort=False).size().to_numpy()

    def fit(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        *,
        eval_frame: pd.DataFrame | None = None,
        early_stopping_rounds: int | None = None,
    ) -> LambdaRankRanker:
        """With `eval_frame` and `early_stopping_rounds`, boosting stops once NDCG@eval_at on
        the eval queries has not improved for that many rounds (`best_iteration_`)."""
        import lightgbm as lgb

        if "label" not in frame:
            raise ValueError("frame has no label column")
        self.feature_cols_ = list(feature_cols)
        self.model_ = lgb.LGBMRanker(**self.params)
        kw: dict = {}
        if eval_frame is not None:
            if "label" not in eval_frame:
                raise ValueError("eval_frame has no label column")
            kw["eval_X"] = (eval_frame[self.feature_cols_],)
            kw["eval_y"] = (eval_frame["label"],)
            kw["eval_group"] = [self._groups(eval_frame)]
            kw["eval_at"] = [self.eval_at]
            if early_stopping_rounds:
                kw["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        self.model_.fit(frame[self.feature_cols_], frame["label"], group=self._groups(frame), **kw)
        best = getattr(self.model_, "best_iteration_", None)
        self.best_iteration_ = int(best) if best else int(self.params["n_estimators"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("fit the ranker first")
        return self.model_.predict(frame[self.feature_cols_])

    def feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model_.booster_.feature_importance("gain"), index=self.feature_cols_
        ).sort_values(ascending=False)

    def rank(self, frame: pd.DataFrame, k: int) -> dict[int, np.ndarray]:
        """Top-k item indices per user, ordered by the ranker's score."""
        scored = frame.assign(_s=self.predict(frame))
        out = {}
        for u, g in scored.groupby(self.group_col, sort=False):
            g = g.sort_values(["_s", "item_idx"], ascending=[False, True])
            out[int(u)] = g["item_idx"].to_numpy()[:k]
        return out
