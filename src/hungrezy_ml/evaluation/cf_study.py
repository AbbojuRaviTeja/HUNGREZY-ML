"""Collaborative filtering study: neighbourhood variants against content-based filtering.

    uv run python -m hungrezy_ml.evaluation.cf_study [--sample N]   # processed Yelp data
    uv run python -m hungrezy_ml.evaluation.cf_study --synthetic     # generated world

Questions it answers, all on the same chronological split and warm test users:
  1. Ranking: do user- and item-based KNN beat content-based filtering, and which
     similarity (cosine, mean-centred, Pearson) ranks best? NDCG / precision / recall /
     coverage, with a paired bootstrap against content-based.
  2. Rating accuracy: RMSE and MAE of the explicit prediction formulas on held-out
     ratings, against the user-mean and global-mean baselines. A model must beat the
     user mean to be adding anything.
  3. Implicit confidence: how alpha in c_ui = 1 + alpha * r_ui (r = number of reviews and
     tips by the user for the place) changes ranking quality.
  4. Cost: fit time and the memory of each stored similarity matrix.

The synthetic world exists to exercise the code end to end. Its numbers describe that
generated data only, never Yelp, and the report says which data it ran on.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.evaluation.evaluate import compare_models
from hungrezy_ml.evaluation.splits import filter_train, partition_by_coldness, temporal_split
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.content import ContentBasedRecommender, item_documents
from hungrezy_ml.recsys.knn import ItemKNNRecommender, UserKNNRecommender

log = logging.getLogger(__name__)

CUISINES = ["Pizza", "Sushi", "Mexican", "Indian", "Burgers", "Thai", "Vegan", "BBQ"]


def synthetic_world(
    n_users: int = 600, n_items: int = 300, visits_per_user: int = 25, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Users with a hidden favourite cuisine; places with a (noisily labelled) cuisine.

    Visits favour the user's cuisine; ratings and repeat visits are higher on a match.
    Cuisine labels are right 70 % of the time, so content-based filtering is informative
    but imperfect, while collaborative signals see the true behaviour.
    """
    rng = np.random.default_rng(seed)
    n_c = len(CUISINES)
    item_taste = rng.integers(0, n_c, n_items)
    label = np.where(rng.random(n_items) < 0.7, item_taste, rng.integers(0, n_c, n_items))
    user_taste = rng.integers(0, n_c, n_users)
    rows = []
    t0 = pd.Timestamp("2018-01-01")
    for u in range(n_users):
        match = item_taste == user_taste[u]
        w = np.where(match, 6.0, 1.0)
        items = rng.choice(n_items, size=visits_per_user, replace=False, p=w / w.sum())
        for i in items:
            m = bool(match[i])
            rating = int(np.clip(round(rng.normal(4.3 if m else 2.8, 0.8)), 1, 5))
            n_rev = 1 + rng.poisson(1.5 if m else 0.2)
            ts = t0 + pd.Timedelta(hours=int(rng.integers(0, 3 * 365 * 24)))
            rows.append((f"u{u}", f"b{i}", rating, ts, ts, n_rev))
    inter = pd.DataFrame(
        rows, columns=["user_id", "business_id", "rating", "first_ts", "last_ts", "n_reviews"]
    )
    inter["rating"] = inter["rating"].astype("int8")
    restaurants = pd.DataFrame(
        {
            "business_id": [f"b{i}" for i in range(n_items)],
            "name": [f"Place {i}" for i in range(n_items)],
            "cuisines": [[CUISINES[c]] for c in label],
            "price_range": rng.integers(1, 5, n_items).astype(float),
        }
    )
    return inter, restaurants


def _timed_fit(model, train: sp.csr_matrix) -> tuple[Any, float]:
    start = time.perf_counter()
    model.fit(train)
    return model, time.perf_counter() - start


def run_study(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame,
    *,
    implicit_events: pd.DataFrame | None = None,
    k: int = 10,
    neighbours: int = 50,
    shrinkage: float = 10.0,
    alphas: tuple[float, ...] = (0.0, 1.0, 5.0),
    min_user: int = 3,
    min_item: int = 3,
) -> dict[str, Any]:
    split = temporal_split(interactions)
    train_df = filter_train(split.train, min_user=min_user, min_item=min_item)
    enc = IdEncoder.fit(train_df)
    tr = enc.transform(train_df)
    warm = enc.transform(partition_by_coldness(split.test, train_df).warm)
    explicit = build_matrix(tr, enc.n_users, enc.n_items)
    relevant = positive_feedback(build_matrix(warm, enc.n_users, enc.n_items))

    # Interaction strength for the implicit models: reviews per pair, plus tips before t1.
    strength_df = tr[["user_idx", "item_idx"]].assign(
        strength=tr["n_reviews"].to_numpy(dtype=float) if "n_reviews" in tr else 1.0
    )
    if implicit_events is not None and len(implicit_events):
        early = implicit_events[pd.to_datetime(implicit_events["event_ts"]) < split.t1]
        tips = enc.transform(early).groupby(["user_idx", "item_idx"]).size()
        tips = tips.rename("tips").reset_index()
        strength_df = strength_df.merge(tips, how="outer", on=["user_idx", "item_idx"])
        strength_df = strength_df.fillna(0.0).assign(strength=lambda d: d["strength"] + d["tips"])[
            ["user_idx", "item_idx", "strength"]
        ]
    strength = build_matrix(strength_df, enc.n_users, enc.n_items, value_col="strength")

    rest = restaurants.set_index("business_id").loc[enc.item_ids].reset_index()
    docs = item_documents(rest)
    tags = [set(c) if c is not None else set() for c in rest["cuisines"]]
    pop = np.diff(explicit.tocsc().indptr)

    kw = {"shrinkage": shrinkage}
    specs: list[tuple[str, Any, sp.csr_matrix]] = [
        ("content", ContentBasedRecommender(docs), explicit)
    ]
    for sim in ("cosine", "centered", "pearson"):
        specs.append(
            (f"item_knn_{sim}", ItemKNNRecommender(neighbours, similarity=sim, **kw), explicit)
        )
        specs.append(
            (f"user_knn_{sim}", UserKNNRecommender(neighbours, similarity=sim, **kw), explicit)
        )
    for a in alphas:
        specs.append(
            (
                f"item_knn_implicit_a{a:g}",
                ItemKNNRecommender(neighbours, implicit=True, alpha=a, **kw),
                strength,
            )
        )
        specs.append(
            (
                f"user_knn_implicit_a{a:g}",
                UserKNNRecommender(neighbours, implicit=True, alpha=a, **kw),
                strength,
            )
        )

    fitted, cost = {}, {}
    for name, model, train in specs:
        log.info("fitting %s", name)
        fitted[name], secs = _timed_fit(model, train)
        cost[name] = {
            "fit_seconds": round(secs, 4),
            "similarity_bytes": getattr(model, "similarity_nbytes", None)
            if hasattr(model, "sim_")
            else None,
        }
    board = compare_models(
        fitted,
        relevant,
        seen=explicit,
        ks=(5, k),
        baseline="content",
        item_popularity=pop,
        item_tags=tags,
    )
    for name, c in cost.items():
        for key, v in c.items():
            board.loc[name, key] = v

    # Rating accuracy on held-out warm ratings (all of them, not only positives).
    users, items = warm["user_idx"].to_numpy(), warm["item_idx"].to_numpy()
    truth = warm["rating"].to_numpy(dtype=float)
    user_mean = fitted["item_knn_centered"].user_means_
    preds = {
        "global_mean": np.full(len(truth), explicit.data.mean() if explicit.nnz else 0.0),
        "user_mean": user_mean[users],
    }
    for kind in ("item", "user"):
        for sim in ("cosine", "centered", "pearson"):
            name = f"{kind}_knn_{sim}"
            preds[name] = fitted[name].predict_many(users, items)
    wavg = ItemKNNRecommender(neighbours, prediction="weighted_average", **kw).fit(explicit)
    preds["item_knn_centered_weighted_average"] = wavg.predict_many(users, items)
    accuracy = pd.DataFrame(
        {
            name: {
                "rmse": float(np.sqrt(np.mean((p - truth) ** 2))) if len(truth) else np.nan,
                "mae": float(np.mean(np.abs(p - truth))) if len(truth) else np.nan,
            }
            for name, p in preds.items()
        }
    ).T.sort_values("rmse")
    return {
        "split": split.summary(),
        "n_train": int(explicit.nnz),
        "n_warm_test": len(truth),
        "n_users": enc.n_users,
        "n_items": enc.n_items,
        "ranking": board,
        "rating_accuracy": accuracy,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare KNN variants with content-based filtering.")
    p.add_argument("--sample", type=int)
    p.add_argument("--synthetic", action="store_true", help="run on a generated world")
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths: ProjectPaths = get_paths().ensure()
    events = None
    if a.synthetic:
        inter, rest = synthetic_world()
        source = "synthetic (generated; not Yelp)"
        suffix = ".synthetic"
    else:
        from hungrezy_ml.data.pipeline import load_processed

        inter = load_processed("interactions", sample=a.sample, paths=paths)
        rest = load_processed("restaurants", sample=a.sample, paths=paths)
        events = load_processed("implicit_events", sample=a.sample, paths=paths)
        source = f"yelp processed data (sample={a.sample})"
        suffix = f".sample{a.sample}" if a.sample else ""
    res = run_study(inter, rest, implicit_events=events, k=a.k)
    out = paths.reports / f"cf_study{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    res["ranking"].to_csv(out / "ranking.csv")
    res["rating_accuracy"].to_csv(out / "rating_accuracy.csv")
    meta = {key: v for key, v in res.items() if key not in ("ranking", "rating_accuracy")}
    (out / "summary.json").write_text(json.dumps({"data": source, **meta}, indent=2))
    cols = [f"ndcg@{a.k}", f"precision@{a.k}", f"recall@{a.k}", "coverage", "fit_seconds"]
    print(f"data: {source}\n")
    print(res["ranking"][[c for c in cols if c in res["ranking"]]].round(4).to_string())
    print()
    print(res["rating_accuracy"].round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
