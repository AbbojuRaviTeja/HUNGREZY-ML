"""Top-K ranking metrics. `recs` is (B x K) item indices with -1 padding; `relevant` is a
(B x I) sparse matrix whose non-zeros are the held-out relevant items of each user.

For one user, with rel_k = 1 if the item at rank k (1-based) is relevant, and R = |relevant|:
    Precision@K = (1/K) sum_k rel_k
    Recall@K    = (1/R) sum_k rel_k
    HitRate@K   = 1 if any rel_k = 1
    DCG@K       = sum_k rel_k / log2(k + 1);  IDCG@K = DCG of the ideal list;  NDCG = DCG/IDCG
    AP@K        = (1/min(R, K)) sum_k P@k * rel_k;  MAP@K = mean over users
Users with R = 0 are excluded: there is nothing to retrieve, so they say nothing about quality.

Beyond accuracy:
    Catalog coverage = |union of recommended items| / I          (does it use the catalogue?)
    Novelty          = mean over recs of -log2(pop_i / U_train)  (less obvious items score higher)
    Intra-list diversity = mean pairwise (1 - Jaccard(cuisines)) within a list
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp


def hits_matrix(recs: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """(B x K) 0/1 matrix: is the item at each rank relevant?"""
    recs = np.asarray(recs)
    rel = relevant.tocsr()
    out = np.zeros(recs.shape, dtype=np.float64)
    for r in range(recs.shape[0]):
        row = rel.indices[rel.indptr[r] : rel.indptr[r + 1]]
        if row.size:
            out[r] = np.isin(recs[r], row) & (recs[r] >= 0)
    return out


def per_user_metrics(recs: np.ndarray, relevant: sp.csr_matrix, k: int) -> dict[str, np.ndarray]:
    """Per-user metric arrays (only users with >= 1 relevant item)."""
    recs = np.asarray(recs)[:, :k]
    n_rel = np.diff(relevant.tocsr().indptr)
    mask = n_rel > 0
    hits = hits_matrix(recs, relevant)[mask]
    n_rel = n_rel[mask].astype(np.float64)
    kk = recs.shape[1]
    ranks = np.arange(1, kk + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    dcg = (hits * discounts).sum(axis=1)
    ideal_len = np.minimum(n_rel, kk).astype(int)
    cum_disc = np.concatenate([[0.0], np.cumsum(discounts)])
    idcg = cum_disc[ideal_len]
    prec_at = np.cumsum(hits, axis=1) / ranks
    ap = (prec_at * hits).sum(axis=1) / np.minimum(n_rel, kk)
    return {
        "precision": hits.sum(axis=1) / k,
        "recall": hits.sum(axis=1) / n_rel,
        "hit_rate": (hits.sum(axis=1) > 0).astype(np.float64),
        "ndcg": np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0),
        "map": ap,
    }


def ranking_metrics(recs: np.ndarray, relevant: sp.csr_matrix, k: int) -> dict[str, float]:
    pu = per_user_metrics(recs, relevant, k)
    n = len(pu["ndcg"])
    out = {f"{m}@{k}": float(v.mean()) if n else float("nan") for m, v in pu.items()}
    out["n_eval_users"] = n
    return out


def catalog_coverage(recs: np.ndarray, n_items: int) -> float:
    r = np.asarray(recs)
    return float(np.unique(r[r >= 0]).size / n_items) if n_items else 0.0


def novelty(recs: np.ndarray, item_popularity: np.ndarray, n_users: int) -> float:
    r = np.asarray(recs)
    r = r[r >= 0]
    if r.size == 0:
        return float("nan")
    p = np.maximum(np.asarray(item_popularity, dtype=np.float64)[r], 1.0) / max(n_users, 1)
    return float(np.mean(-np.log2(p)))


def intra_list_diversity(recs: np.ndarray, item_tags: Sequence[set[str]]) -> float:
    vals = []
    for row in np.asarray(recs):
        items = [int(i) for i in row if i >= 0]
        if len(items) < 2:
            continue
        d = []
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                ta, tb = item_tags[items[a]], item_tags[items[b]]
                union = ta | tb
                d.append(1.0 - (len(ta & tb) / len(union) if union else 0.0))
        vals.append(np.mean(d))
    return float(np.mean(vals)) if vals else float("nan")


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """CI for mean(a - b) over the SAME users. If the CI excludes 0, the gap is unlikely noise."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be equal-length, non-empty per-user arrays")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, (n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
    }
