"""Learned user and restaurant embeddings: export, reload and a sanity diagnostic.

An embedding is a row of a factor matrix: p_u for a user, q_i for a restaurant. The model
only ever uses dot products p_u . q_i, so the individual dimensions have no fixed meaning
(any rotation P R, Q R with R orthogonal scores identically). What carries meaning is
geometry: restaurants with nearby vectors are liked by the same people.

Files are keyed by the original string IDs, never by matrix row numbers, because row
numbers change every time the encoder is refitted.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def embedding_frame(ids: Sequence[str], factors: np.ndarray, id_col: str) -> pd.DataFrame:
    """One row per entity: the ID, then e0..e{f-1} as float32."""
    factors = np.asarray(factors)
    if factors.ndim != 2 or factors.shape[0] != len(ids):
        raise ValueError("need one factor row per id")
    cols = {f"e{j}": factors[:, j].astype(np.float32) for j in range(factors.shape[1])}
    return pd.DataFrame({id_col: np.asarray(ids, dtype=object), **cols})


def export_embeddings(
    user_ids: Sequence[str],
    item_ids: Sequence[str],
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    out_dir: Path,
    *,
    prefix: str,
) -> dict[str, Path]:
    """Write <prefix>_user_embeddings.parquet and <prefix>_restaurant_embeddings.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "users": out_dir / f"{prefix}_user_embeddings.parquet",
        "restaurants": out_dir / f"{prefix}_restaurant_embeddings.parquet",
    }
    embedding_frame(user_ids, user_factors, "user_id").to_parquet(paths["users"], index=False)
    embedding_frame(item_ids, item_factors, "business_id").to_parquet(
        paths["restaurants"], index=False
    )
    return paths


def load_embeddings(path: Path) -> tuple[pd.Index, np.ndarray]:
    """(ids, factor matrix) from a file written by export_embeddings."""
    df = pd.read_parquet(path)
    id_col = df.columns[0]
    cols = sorted((c for c in df.columns[1:]), key=lambda c: int(c[1:]))
    return pd.Index(df[id_col], name=id_col), df[cols].to_numpy(dtype=np.float32)


def neighbour_tag_agreement(
    item_factors: np.ndarray,
    tags: Sequence[set[str]],
    *,
    k: int = 10,
    max_queries: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Do embedding neighbours share a category more often than random pairs do?

    For each restaurant with tags: the share of its k nearest neighbours (cosine) that share
    at least one tag. `random` is the same share for k uniformly drawn restaurants, the
    chance level. Tags are never used in training, so lift > 1 means the factors learned
    something about cuisine from behaviour alone. At most `max_queries` restaurants (a
    seeded sample) are scored, each against the whole catalogue: O(max_queries I f).
    """
    q = np.asarray(item_factors, dtype=np.float64)
    n = q.shape[0]
    has = np.array([bool(t) for t in tags])
    if n < 2 or not has.any():
        return {"neighbours": float("nan"), "random": float("nan"), "lift": float("nan")}
    k = min(k, n - 1)
    norms = np.linalg.norm(q, axis=1)
    norms[norms == 0] = 1.0
    unit = q / norms[:, None]
    rng = np.random.default_rng(seed)

    def share(i: int, others: np.ndarray) -> float:
        return float(np.mean([bool(tags[i] & tags[j]) for j in others]))

    queries = np.flatnonzero(has)
    if queries.size > max_queries:
        queries = np.sort(rng.choice(queries, size=max_queries, replace=False))
    near, rand = [], []
    for i in queries:
        sims = unit @ unit[i]
        sims[i] = -np.inf
        nn = np.argpartition(-sims, k - 1)[:k]
        near.append(share(i, nn))
        pool = np.delete(np.arange(n), i)
        rand.append(share(i, rng.choice(pool, size=k, replace=False)))
    a, b = float(np.mean(near)), float(np.mean(rand))
    return {"neighbours": a, "random": b, "lift": a / b if b > 0 else float("nan")}
