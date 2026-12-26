"""Evaluate recommenders on a held-out matrix with a consistent protocol.

Every model is evaluated on the SAME users, the SAME relevant sets, with the SAME exclusion
(all training interactions) and eligibility mask, so the numbers are comparable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.evaluation import metrics as M
from hungrezy_ml.recsys.base import Recommender


def eval_users(relevant: sp.csr_matrix) -> np.ndarray:
    return np.flatnonzero(np.diff(relevant.tocsr().indptr) > 0)


def recommend_batched(
    model: Recommender,
    users: np.ndarray,
    k: int,
    *,
    seen: sp.csr_matrix,
    eligible: np.ndarray | None = None,
    batch_size: int = 1024,
) -> np.ndarray:
    """Recommend in batches so a dense (users x items) score matrix never gets too big."""
    out = np.full((users.size, k), -1, dtype=np.int64)
    for s in range(0, users.size, batch_size):
        b = users[s : s + batch_size]
        out[s : s + b.size], _ = model.recommend(b, k, seen=seen, eligible=eligible)
    return out


def evaluate_model(
    model: Recommender,
    relevant: sp.csr_matrix,
    *,
    seen: sp.csr_matrix,
    ks: Sequence[int] = (10,),
    eligible: np.ndarray | None = None,
    item_popularity: np.ndarray | None = None,
    item_tags: Sequence[set[str]] | None = None,
) -> tuple[dict[str, float], dict[int, dict[str, np.ndarray]]]:
    """Returns (summary metrics, per-user metric arrays per k for significance tests)."""
    users = eval_users(relevant)
    kmax = max(ks)
    recs = recommend_batched(model, users, kmax, seen=seen, eligible=eligible)
    rel = relevant.tocsr()[users]
    summary: dict[str, float] = {"model": model.name}  # type: ignore[dict-item]
    per_user = {}
    for k in ks:
        summary |= M.ranking_metrics(recs, rel, k)
        per_user[k] = M.per_user_metrics(recs, rel, k)
    summary["coverage"] = M.catalog_coverage(recs, relevant.shape[1])
    if item_popularity is not None:
        summary["novelty"] = M.novelty(recs, item_popularity, seen.shape[0])
    if item_tags is not None:
        summary["diversity"] = M.intra_list_diversity(recs, item_tags)
    return summary, per_user


def compare_models(
    models: Mapping[str, Recommender],
    relevant: sp.csr_matrix,
    *,
    seen: sp.csr_matrix,
    ks: Sequence[int] = (10,),
    baseline: str | None = None,
    significance_metric: str = "ndcg",
    **kwargs: Any,
) -> pd.DataFrame:
    """Leaderboard; with `baseline`, adds a paired-bootstrap CI vs the baseline per model."""
    rows, per = [], {}
    for name, model in models.items():
        s, pu = evaluate_model(model, relevant, seen=seen, ks=ks, **kwargs)
        s["model"] = name
        rows.append(s)
        per[name] = pu
    df = pd.DataFrame(rows).set_index("model")
    if baseline is not None:
        k = max(ks)
        base = per[baseline][k][significance_metric]
        for name in models:
            if name == baseline:
                continue
            ci = M.paired_bootstrap(per[name][k][significance_metric], base)
            df.loc[name, f"{significance_metric}@{k}_vs_{baseline}"] = ci["mean_diff"]
            df.loc[name, "ci_low"], df.loc[name, "ci_high"] = ci["ci_low"], ci["ci_high"]
            df.loc[name, "significant"] = ci["significant"]
    return df.sort_values(f"ndcg@{max(ks)}", ascending=False)


def grid_search(
    make_model: Callable[..., Recommender],
    grid: Mapping[str, Iterable[Any]],
    train: sp.csr_matrix,
    val_relevant: sp.csr_matrix,
    *,
    seen: sp.csr_matrix | None = None,
    k: int = 10,
    metric: str = "ndcg",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Exhaustive search on the VALIDATION set. The test set is never passed in here."""
    keys = list(grid)
    results = []
    for values in product(*(list(grid[key]) for key in keys)):
        params = dict(zip(keys, values, strict=True))
        model = make_model(**params).fit(train)
        s, _ = evaluate_model(
            model, val_relevant, seen=seen if seen is not None else train, ks=(k,)
        )
        results.append({**params, f"{metric}@{k}": s[f"{metric}@{k}"]})
    df = pd.DataFrame(results).sort_values(f"{metric}@{k}", ascending=False, kind="stable")
    best = {key: df.iloc[0][key] for key in keys}
    return best, df.reset_index(drop=True)
