"""Top-K ranking metrics. `recs` is (B x K) item indices with -1 padding; `relevant` is a
(B x I) sparse matrix whose non-zeros are the held-out relevant items of each user.

For one user, with rel_k = 1 if the item at rank k (1-based) is relevant, and R = |relevant|:
    Precision@K = (1/K) sum_k rel_k
    Recall@K    = (1/R) sum_k rel_k
    HitRate@K   = 1 if any rel_k = 1
    DCG@K       = sum_k (2^g_k - 1) / log2(k + 1);  IDCG@K = DCG of the ideal list;  NDCG = DCG/IDCG
    AP@K        = (1/min(R, K)) sum_k P@k * rel_k;  MAP@K = mean over users
g_k is the graded relevance of the item at rank k (the value stored in `relevant`) when
gains="exponential", and 1 / 0 when gains="binary" (the default; then 2^1 - 1 = 1 and the
formula is the usual binary DCG). Precision, recall, hit rate and MAP are always binary.
Users with R = 0 are excluded: there is nothing to retrieve, so they say nothing about quality.

Beyond accuracy:
    Catalog coverage = |union of recommended items| / I          (does it use the catalogue?)
    User coverage    = share of users who got at least `min_items` recommendations
    Novelty          = mean over recs of -log2(pop_i / U_train)  (less obvious items score higher)
    Intra-list diversity = mean pairwise (1 - Jaccard(cuisines)) within a list
    Popularity bias  = ARP (mean training popularity of recommended items), its ratio to
                       the catalogue's mean popularity, the share of slots taken by the short
                       head (the 20 % most popular items), and the Gini coefficient of
                       exposure (0 = every item shown equally often).

Rating prediction is a different task: RMSE = sqrt(mean (r - r_hat)^2) and MAE = mean |r - r_hat|
over held-out (user, item, rating) triples. They say how close a predicted star rating is,
not whether the top of a list is right, and a model can win one and lose the other. They
are reported in a separate table and never mixed with the top-K metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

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


def gains_matrix(recs: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """(B x K) graded relevance of the item at each rank (0 if not relevant)."""
    recs = np.asarray(recs)
    rel = relevant.tocsr()
    out = np.zeros(recs.shape, dtype=np.float64)
    for r in range(recs.shape[0]):
        lo, hi = rel.indptr[r], rel.indptr[r + 1]
        if hi > lo:
            lookup = dict(zip(rel.indices[lo:hi].tolist(), rel.data[lo:hi].tolist(), strict=True))
            out[r] = [lookup.get(int(i), 0.0) if i >= 0 else 0.0 for i in recs[r]]
    return out


def per_user_metrics(
    recs: np.ndarray,
    relevant: sp.csr_matrix,
    k: int,
    *,
    gains: Literal["binary", "exponential"] = "binary",
) -> dict[str, np.ndarray]:
    """Per-user metric arrays (only users with >= 1 relevant item)."""
    if gains not in ("binary", "exponential"):
        raise ValueError(f"unknown gains {gains!r}")
    recs = np.asarray(recs)[:, :k]
    relevant = relevant.tocsr()
    n_rel = np.diff(relevant.indptr)
    mask = n_rel > 0
    hits = hits_matrix(recs, relevant)[mask]
    n_rel = n_rel[mask].astype(np.float64)
    kk = recs.shape[1]
    ranks = np.arange(1, kk + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    if gains == "binary":
        dcg = (hits * discounts).sum(axis=1)
        ideal_len = np.minimum(n_rel, kk).astype(int)
        cum_disc = np.concatenate([[0.0], np.cumsum(discounts)])
        idcg = cum_disc[ideal_len]
    else:
        g = gains_matrix(recs, relevant)[mask]
        if (g < 0).any() or (relevant.data < 0).any():
            raise ValueError("graded relevance must be >= 0")
        dcg = ((2.0**g - 1.0) * discounts).sum(axis=1)
        rows = np.flatnonzero(mask)
        idcg = np.zeros(rows.size)
        for j, r in enumerate(rows):
            best = np.sort(relevant.data[relevant.indptr[r] : relevant.indptr[r + 1]])[::-1][:kk]
            idcg[j] = ((2.0**best - 1.0) * discounts[: best.size]).sum()
    prec_at = np.cumsum(hits, axis=1) / ranks
    ap = (prec_at * hits).sum(axis=1) / np.minimum(n_rel, kk)
    return {
        "precision": hits.sum(axis=1) / k,
        "recall": hits.sum(axis=1) / n_rel,
        "hit_rate": (hits.sum(axis=1) > 0).astype(np.float64),
        "ndcg": np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0),
        "map": ap,
    }


def ranking_metrics(
    recs: np.ndarray,
    relevant: sp.csr_matrix,
    k: int,
    *,
    gains: Literal["binary", "exponential"] = "binary",
) -> dict[str, float]:
    pu = per_user_metrics(recs, relevant, k, gains=gains)
    n = len(pu["ndcg"])
    out = {f"{m}@{k}": float(v.mean()) if n else float("nan") for m, v in pu.items()}
    out["n_eval_users"] = n
    return out


def catalog_coverage(recs: np.ndarray, n_items: int) -> float:
    r = np.asarray(recs)
    return float(np.unique(r[r >= 0]).size / n_items) if n_items else 0.0


def user_coverage(recs: np.ndarray, min_items: int = 1) -> float:
    """Share of users (rows) who received at least `min_items` recommendations."""
    r = np.asarray(recs)
    if r.shape[0] == 0:
        return float("nan")
    return float(np.mean((r >= 0).sum(axis=1) >= min_items))


def gini(x: np.ndarray) -> float:
    """Gini coefficient of non-negative values: 0 = perfectly even, -> 1 = all on one."""
    v = np.sort(np.asarray(x, dtype=np.float64))
    if v.size == 0 or v.sum() <= 0:
        return 0.0
    n = v.size
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


def popularity_bias(
    recs: np.ndarray, item_popularity: np.ndarray, *, head_share: float = 0.2
) -> dict[str, float]:
    """How much a model leans on already-popular restaurants.

    arp:          mean training popularity of recommended items (Abdollahpouri et al.)
    arp_lift:     arp / mean popularity over the catalogue (1 = no bias toward popular)
    head_slots:   share of recommendation slots taken by the short head, the most popular
                  items that together hold `head_share` of the catalogue (by count of items)
    exposure_gini: Gini of how often each catalogue item is recommended
    """
    pop = np.asarray(item_popularity, dtype=np.float64)
    r = np.asarray(recs)
    r = r[r >= 0]
    if r.size == 0 or pop.size == 0:
        return {
            "arp": float("nan"),
            "arp_lift": float("nan"),
            "head_slots": float("nan"),
            "exposure_gini": float("nan"),
        }
    n_head = max(1, int(np.ceil(head_share * pop.size)))
    head = np.argsort(-pop, kind="stable")[:n_head]
    arp = float(pop[r].mean())
    mean_pop = float(pop.mean())
    return {
        "arp": arp,
        "arp_lift": arp / mean_pop if mean_pop > 0 else float("nan"),
        "head_slots": float(np.isin(r, head).mean()),
        "exposure_gini": gini(np.bincount(r, minlength=pop.size)),
    }


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t, p = _pair(y_true, y_pred)
    return float(np.sqrt(np.mean((t - p) ** 2))) if t.size else float("nan")


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t, p = _pair(y_true, y_pred)
    return float(np.mean(np.abs(t - p))) if t.size else float("nan")


def _pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.isfinite(t).all() or not np.isfinite(p).all():
        raise ValueError("ratings and predictions must be finite")
    return t, p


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
