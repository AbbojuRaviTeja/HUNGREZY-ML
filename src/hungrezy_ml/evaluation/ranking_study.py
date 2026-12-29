"""Model evaluation and learning-to-rank study: which ranker should production use?

    uv run python -m hungrezy_ml.evaluation.ranking_study --synthetic       # generated world
    uv run python -m hungrezy_ml.evaluation.ranking_study [--sample N]      # processed Yelp

Protocol (chronological, no leakage):
    train  [.., t1)   every model, the popularity prior, item statistics, homes, features
    val    [t1, t2)   users split ONCE, by user, into
                        A (70 %): tune the blend's weights, train and tune the LightGBM ranker
                        B (30 %): choose the final model (neither the blend nor the ranker
                                  has seen these users' labels)
    test   [t2, ..)   scored once per model, after the choice is made

All candidate models rank the SAME candidate pools (the hybrid engine's), so the comparison
isolates the ranking stage. Ranker features are computed from data before t1 only and
labels come from t1 on (`ranking_features.check_label_window`).

Also measured:
    * global vs per-user temporal split: metric levels and how much training data comes
      from after the test period starts (the per-user split's leak)
    * rating prediction (RMSE / MAE) kept apart from top-K ranking, and whether the model
      with the best RMSE also ranks best
Runs are logged to MLflow (reports/mlflow/) unless --no-mlflow.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.config import get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.evaluation import metrics as M
from hungrezy_ml.evaluation.evaluate import compare_models
from hungrezy_ml.evaluation.hybrid_study import (
    StudySetting,
    build_setting,
    synthetic_geo_world,
)
from hungrezy_ml.evaluation.splits import (
    TemporalSplit,
    future_leakage,
    per_user_temporal_split,
    temporal_split,
)
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.hybrid_engine import (
    CORE,
    HybridConfig,
    evaluate_weights,
    tune_weights,
    tuning_data,
)
from hungrezy_ml.recsys.knn import ItemKNNRecommender
from hungrezy_ml.recsys.ltr import LambdaRankRanker
from hungrezy_ml.recsys.mf import ALSRecommender, MatrixFactorization, baseline_biases
from hungrezy_ml.recsys.popularity import PopularityRecommender
from hungrezy_ml.recsys.ranking_features import (
    FeatureStore,
    candidate_features,
    check_label_window,
    feature_columns,
)

log = logging.getLogger(__name__)

RANKER_GRID = [
    {"num_leaves": nl, "min_child_samples": mc, "learning_rate": 0.05}
    for nl in (15, 31, 63)
    for mc in (20, 50)
]


# ------------------------------------------------------------------ helpers


def grades(window: pd.DataFrame, item_ids: pd.Index) -> dict[str, dict[int, int]]:
    """Graded relevance per user: 5 stars -> 2, 4 stars -> 1 (lower ratings are not
    relevant: a visit that disappointed is not a success)."""
    pos = window[window["rating"] >= 4]
    idx = item_ids.get_indexer(pos["business_id"])
    out: dict[str, dict[int, int]] = {}
    for u, i, r in zip(pos["user_id"], idx, pos["rating"], strict=True):
        if i >= 0:
            g = 2 if r >= 5 else 1
            d = out.setdefault(u, {})
            d[int(i)] = max(d.get(int(i), 0), g)
    return out


def _rel_matrix(rel: list[dict[int, int]] | list[np.ndarray], n_items: int, graded: bool):
    m = sp.lil_matrix((len(rel), n_items))
    for r, items in enumerate(rel):
        if isinstance(items, dict):
            for i, g in items.items():
                m[r, i] = float(g) if graded else 1.0
        else:
            m[r, items] = 1.0
    return m.tocsr()


def evaluate_lists(
    recs: np.ndarray,
    rel: list[dict[int, int]],
    *,
    k: int,
    n_items: int,
    tags,
    popularity: np.ndarray,
    n_train_users: int,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Every top-K metric of the framework for one model's lists (one row per request)."""
    binary = _rel_matrix(rel, n_items, graded=False)
    graded = _rel_matrix(rel, n_items, graded=True)
    out = M.ranking_metrics(recs, binary, k)
    g = M.ranking_metrics(recs, graded, k, gains="exponential")
    out[f"ndcg_graded@{k}"] = g[f"ndcg@{k}"]
    out["catalog_coverage"] = M.catalog_coverage(recs, n_items)
    out["user_coverage"] = M.user_coverage(recs, min_items=k)
    out["diversity"] = M.intra_list_diversity(recs, tags)
    out["novelty"] = M.novelty(recs, popularity, n_train_users)
    out |= {f"pop_{a}": b for a, b in M.popularity_bias(recs, popularity).items()}
    per_user = M.per_user_metrics(recs, binary, k)
    return out, per_user


def _top_k(scores: np.ndarray, items: np.ndarray, k: int) -> np.ndarray:
    order = np.lexsort((items, -scores))[:k]
    return items[order]


# ------------------------------------------------------------------ ranker data


def ranker_frame(
    setting: StudySetting,
    hybrid,
    store: FeatureStore,
    contexts,
    pools,
    users: list[str],
    grade_of: dict[str, dict[int, int]],
    user_recency: dict[str, float],
    *,
    qid_start: int = 0,
) -> pd.DataFrame:
    frames = []
    for q, (u, ctx, (pool, raw)) in enumerate(zip(users, contexts, pools, strict=True)):
        f = candidate_features(
            hybrid, ctx, pool, raw, store, user_days_since_last=user_recency.get(u, np.nan)
        )
        g = grade_of.get(u, {})
        f["label"] = np.array([g.get(int(i), 0) for i in pool.items], dtype=np.int8)
        f.insert(0, "qid", qid_start + q)
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _with_positives(frame: pd.DataFrame) -> pd.DataFrame:
    """Queries without a positive carry no LambdaRank gradient, and LightGBM scores their
    NDCG as 1, which would inflate early-stopping curves: keep only queries with one."""
    has = frame.groupby("qid")["label"].transform("max") > 0
    return frame[has].reset_index(drop=True)


def rank_frame(ranker: LambdaRankRanker, frame: pd.DataFrame, n_queries: int, k: int):
    recs = np.full((n_queries, k), -1, dtype=np.int64)
    if frame.empty:
        return recs
    s = ranker.predict(frame)
    q = frame["qid"].to_numpy()
    items = frame["item_idx"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1, q.size]
    for a, b in itertools.pairwise(starts):
        top = _top_k(s[a:b], items[a:b], k)
        recs[int(q[a]), : top.size] = top  # qid = row: a query with no candidates stays -1
    return recs


def tune_ranker(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    cols: list[str],
    *,
    k: int,
    seed: int,
    grid: list[dict] | None = None,
    max_rounds: int = 1000,
    patience: int = 50,
) -> tuple[dict, pd.DataFrame]:
    """Small grid with early stopping on held-out validation queries (NDCG@k)."""
    rows = []
    for params in grid or RANKER_GRID:
        r = LambdaRankRanker(
            n_estimators=max_rounds, seed=seed, group_col="qid", eval_at=k, **params
        ).fit(train, cols, eval_frame=valid, early_stopping_rounds=patience)
        score = float(r.model_.best_score_["valid_0"][f"ndcg@{k}"])
        rows.append({**params, "best_iteration": r.best_iteration_, f"ndcg@{k}": score})
    table = pd.DataFrame(rows).sort_values(f"ndcg@{k}", ascending=False, kind="stable")
    table = table.reset_index(drop=True)
    best = {c: _py(table.loc[0, c]) for c in table.columns}
    return best, table


# ------------------------------------------------------------------ split investigation


def split_investigation(
    interactions: pd.DataFrame, *, k: int = 10, factors: int = 32, seed: int = 0
) -> pd.DataFrame:
    """The same three models under a global and a per-user temporal split."""
    rows = []
    splits: dict[str, TemporalSplit] = {
        "global": temporal_split(interactions),
        "per_user_last_2": per_user_temporal_split(interactions, val_n=1, test_n=2, min_train=3),
    }
    for name, s in splits.items():
        enc = IdEncoder.fit(s.train)
        tr = enc.transform(s.train)
        test = s.test[
            s.test["user_id"].isin(enc.user_ids) & s.test["business_id"].isin(enc.item_ids)
        ]
        te = enc.transform(test)
        explicit = build_matrix(tr, enc.n_users, enc.n_items)
        positives = positive_feedback(explicit)
        relevant = positive_feedback(build_matrix(te, enc.n_users, enc.n_items))
        models = {
            "popularity": PopularityRecommender("count").fit(positives),
            "item_knn": ItemKNNRecommender(50, implicit=True, alpha=0.0, shrinkage=10.0).fit(
                positives
            ),
            "als": ALSRecommender(factors, iterations=15, seed=seed).fit(positives),
        }
        board = compare_models(models, relevant, seen=explicit, ks=(k,))
        leak = future_leakage(s)
        for model, row in board.iterrows():
            rows.append(
                {
                    "split": name,
                    "model": model,
                    "eval_users": int(row["n_eval_users"]),
                    f"ndcg@{k}": row[f"ndcg@{k}"],
                    f"recall@{k}": row[f"recall@{k}"],
                    **{f"train_{a}": b for a, b in leak.items()},
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ rating prediction


def rating_prediction(setting: StudySetting, *, factors: int, seed: int) -> pd.DataFrame:
    """RMSE / MAE on held-out TEST ratings of known (user, item) pairs, and how each
    model ranks the same test users' candidate pools (NDCG): two different questions."""
    st = setting
    enc, explicit = st.enc, st.explicit
    users_known = st.split.test["user_id"].isin(enc.user_ids)
    items_known = st.split.test["business_id"].isin(st.item_ids)
    t = st.split.test[users_known & items_known]
    v = st.split.val[
        st.split.val["user_id"].isin(enc.user_ids) & st.split.val["business_id"].isin(st.item_ids)
    ]
    tu = enc.user_ids.get_indexer(t["user_id"])
    ti = st.item_ids.get_indexer(t["business_id"])
    truth = t["rating"].to_numpy(float)
    valid = sp.csr_matrix(
        (
            v["rating"].to_numpy(float),
            (enc.user_ids.get_indexer(v["user_id"]), st.item_ids.get_indexer(v["business_id"])),
        ),
        shape=explicit.shape,
    )
    mu, bu, bi = baseline_biases(explicit)
    mf = MatrixFactorization(factors, biased=True, epochs=60, reg=0.05, patience=5, seed=seed).fit(
        explicit, valid
    )
    preds = {
        "global_mean": np.full(truth.size, mu),
        "baseline_biases": mu + bu[tu] + bi[ti],
        "biased_mf": mf.predict(tu, ti),
    }
    rows = []
    for name, p in preds.items():
        p = np.clip(p, 1.0, 5.0)
        rows.append(
            {
                "model": name,
                "test_pairs": truth.size,
                "rmse": M.rmse(truth, p),
                "mae": M.mae(truth, p),
            }
        )
    return pd.DataFrame(rows).set_index("model")


# ------------------------------------------------------------------ the study


def run_ranking_study(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame,
    onboarding: pd.DataFrame | None = None,
    *,
    k: int = 10,
    factors: int = 32,
    candidates_per_source: int = 100,
    grid_step: float = 0.1,
    selection_share: float = 0.3,
    ranker_grid: list[dict] | None = None,
    max_rounds: int = 1000,
    seed: int = 0,
    tracker: Any = None,
    dataset_version: str = "unknown",
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    if not 0 < selection_share < 1:
        raise ValueError("selection_share must be in (0, 1)")
    st = build_setting(
        interactions,
        restaurants,
        onboarding,
        k=k,
        factors=factors,
        candidates_per_source=candidates_per_source,
        seed=seed,
    )
    split, item_ids, n_items = st.split, st.item_ids, st.n_items
    rng = np.random.default_rng(seed + 1)

    # Validation users -> A (tune / train) and B (select). By user, so B is unseen.
    n_val = len(st.val_users)
    perm = rng.permutation(n_val)
    n_b = max(1, round(selection_share * n_val))
    b_idx, a_idx = np.sort(perm[:n_b]), np.sort(perm[n_b:])
    if a_idx.size == 0:
        raise ValueError("too few validation users to split into A and B")

    def take(seq, idx):
        return [seq[i] for i in idx]

    users_a, users_b = take(st.val_users, a_idx), take(st.val_users, b_idx)
    ctx_a, ctx_b = take(st.val_ctx, a_idx), take(st.val_ctx, b_idx)
    pools_a, pools_b = take(st.val_pools, a_idx), take(st.val_pools, b_idx)
    rel_a = take(st.val_rel, a_idx)  # B is scored with graded labels below

    # ---------------------------------------- 1. weighted blend, tuned on A
    base = replace(st.base, normalization="minmax", missing="typical")
    data_a = tuning_data(st.make(base), ctx_a, rel_a, pools=pools_a)
    kw = {"k": k, "missing": base.missing, "sparse_k0": base.sparse_k0, "step": grid_step}
    core_w, _ = tune_weights(data_a, tune=list(CORE), **kw)
    full_w, _ = tune_weights(data_a, method="coordinate", start=core_w, **kw)
    v_core = evaluate_weights(data_a, core_w, k=k, missing=base.missing)
    v_full = evaluate_weights(data_a, full_w, k=k, missing=base.missing)
    tuned_cfg = replace(base, weights=full_w if v_full >= v_core else core_w)

    # ---------------------------------------- 2. LightGBM LambdaRank, trained on A
    store = FeatureStore.fit(split.train, item_ids, split.t1, st.lat, st.lon)
    check_label_window(store, split.t1)
    last = pd.to_datetime(split.train["first_ts"]).groupby(split.train["user_id"]).max()
    user_recency = ((split.t1 - last).dt.total_seconds() / 86400).to_dict()
    val_grades = grades(split.val, item_ids)
    test_grades = grades(split.test, item_ids)
    h_feat = st.make(base)
    cols = feature_columns(h_feat)
    frame_a = ranker_frame(st, h_feat, store, ctx_a, pools_a, users_a, val_grades, user_recency)
    frame_b = ranker_frame(st, h_feat, store, ctx_b, pools_b, users_b, val_grades, user_recency)
    # inner split of A for early stopping and the grid
    qa = np.unique(frame_a["qid"]) if not frame_a.empty else np.array([], dtype=int)
    inner = rng.permutation(qa)[: max(1, qa.size // 5)]
    fit_part = _with_positives(frame_a[~frame_a["qid"].isin(inner)])
    stop_part = _with_positives(frame_a[frame_a["qid"].isin(inner)])
    best_params, ranker_table = tune_ranker(
        fit_part, stop_part, cols, k=k, seed=seed, grid=ranker_grid, max_rounds=max_rounds
    )
    ranker = LambdaRankRanker(
        n_estimators=int(best_params["best_iteration"]),
        num_leaves=int(best_params["num_leaves"]),
        min_child_samples=int(best_params["min_child_samples"]),
        learning_rate=float(best_params["learning_rate"]),
        seed=seed,
        group_col="qid",
        eval_at=k,
    ).fit(_with_positives(frame_a), cols)

    # ---------------------------------------- 3. choose on B, then test once
    pop_counts = np.asarray(store.reviews)
    n_train_users = st.enc.n_users

    def blend_recs(cfg: HybridConfig, ctxs, pools) -> np.ndarray:
        h = st.make(cfg)
        return st.rank_all(h, ctxs, pools)

    candidates: dict[str, Any] = {
        "only_popularity": replace(base, weights={"popularity": 1.0}),
        "only_content": replace(base, weights={"content": 1.0}),
        "only_cf": replace(base, weights={"cf": 1.0}),
        "only_mf": replace(base, weights={"mf": 1.0}),
        "hybrid_default": st.base,
        "hybrid_tuned": tuned_cfg,
        "lambdarank": ranker,
    }
    test_users = st.test_users
    frame_test = ranker_frame(
        st, h_feat, store, st.test_ctx, st.test_pools, test_users, test_grades, user_recency
    )
    rel_b_graded = [val_grades.get(u, {}) for u in users_b]
    rel_test_graded = [test_grades.get(u, {}) for u in test_users]

    def lists(model, which: str) -> np.ndarray:
        if isinstance(model, LambdaRankRanker):
            fr, n = (frame_b, len(users_b)) if which == "B" else (frame_test, len(test_users))
            return rank_frame(model, fr, n, k)
        ctxs, pools = (ctx_b, pools_b) if which == "B" else (st.test_ctx, st.test_pools)
        return blend_recs(model, ctxs, pools)

    sel_rows, test_rows, test_pu, test_recs = {}, {}, {}, {}
    common = {
        "k": k,
        "n_items": n_items,
        "tags": st.tags,
        "popularity": pop_counts,
        "n_train_users": n_train_users,
    }
    for name, model in candidates.items():
        sel_rows[name], _ = evaluate_lists(lists(model, "B"), rel_b_graded, **common)
    selection = pd.DataFrame(sel_rows).T.sort_values(f"ndcg@{k}", ascending=False)
    final = str(selection.index[0])
    for name, model in candidates.items():
        recs = lists(model, "test")
        test_recs[name] = recs
        test_rows[name], test_pu[name] = evaluate_lists(recs, rel_test_graded, **common)
    test = pd.DataFrame(test_rows).T
    singles = [n for n in candidates if n.startswith("only_")]
    best_single = str(selection.loc[singles, f"ndcg@{k}"].idxmax())  # chosen on B, not test
    for name in test.index:
        for ref in (best_single, "hybrid_tuned"):
            if name == ref:
                continue
            ci = M.paired_bootstrap(test_pu[name]["ndcg"], test_pu[ref]["ndcg"], seed=seed)
            test.loc[name, f"gain_vs_{ref}"] = ci["mean_diff"]
            test.loc[name, f"ci_low_vs_{ref}"] = ci["ci_low"]
            test.loc[name, f"ci_high_vs_{ref}"] = ci["ci_high"]
            test.loc[name, f"significant_vs_{ref}"] = ci["significant"]
    test = test.sort_values(f"ndcg@{k}", ascending=False)

    # ---------------------------------------- 4. side questions
    splits_table = split_investigation(interactions, k=k, factors=factors, seed=seed)
    ratings = rating_prediction(st, factors=factors, seed=seed)
    importance = ranker.feature_importance()

    res = {
        "split": split.summary(),
        "n_items": n_items,
        "users": {"val_A": len(users_a), "val_B": len(users_b), "test": len(test_users)},
        "ranker_rows": {"A": len(frame_a), "B": len(frame_b), "test": len(frame_test)},
        "features": cols,
        "tuned_weights": tuned_cfg.weights,
        "ranker_params": {k_: _py(v) for k_, v in best_params.items()},
        "ranker_grid": ranker_table,
        "selection": selection,
        "final_model": final,
        "best_single_source": best_single,
        "test": test,
        "split_investigation": splits_table,
        "rating_prediction": ratings,
        "feature_importance": importance,
        "dataset_version": dataset_version,
    }
    if tracker is not None:
        _log_runs(tracker, res, candidates, ranker, artifact_dir, k)
    return res


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def _log_runs(tracker, res, candidates, ranker, artifact_dir: Path | None, k: int) -> None:
    artifacts: list[Path] = []
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifact_dir / "lambdarank_model.txt"
        ranker.model_.booster_.save_model(str(model_path))
        imp_path = artifact_dir / "feature_importance.csv"
        res["feature_importance"].rename("gain").to_csv(imp_path)
        artifacts = [model_path, imp_path]
    for name, model in candidates.items():
        if isinstance(model, LambdaRankRanker):
            params = {**model.params, "features": ",".join(model.feature_cols_)}
            config = {
                "ranker": model.params,
                "features": model.feature_cols_,
                "grid": res["ranker_grid"].to_dict("records"),
            }
            files = artifacts
        else:
            params = model.as_dict()
            config = model.as_dict()
            files = []
        metrics = {f"val_{m}": v for m, v in res["selection"].loc[name].items()}
        metrics |= {
            f"test_{m}": v
            for m, v in res["test"].loc[name].items()
            if not str(m).startswith(("gain_", "ci_", "significant_"))
        }
        tracker.log_run(
            name,
            dataset_version=res["dataset_version"],
            params=params,
            metrics=metrics,
            config={"model": config, "split": res["split"], "users": res["users"], "k": k},
            artifacts=files,
            tags={"selected": str(name == res["final_model"]).lower(), "study": "ranking"},
        )


# ------------------------------------------------------------------ report


def _md(df: pd.DataFrame, digits: int = 4) -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    head = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            cells.append(f"{v:.{digits}f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(res: dict[str, Any], out: Path, source: str, k: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key in ("selection", "test", "ranker_grid", "split_investigation", "rating_prediction"):
        res[key].to_csv(out / f"{key}.csv")
    res["feature_importance"].rename("gain").to_csv(out / "feature_importance.csv")
    summary = {
        key: res[key]
        for key in (
            "split",
            "n_items",
            "users",
            "ranker_rows",
            "features",
            "tuned_weights",
            "ranker_params",
            "final_model",
            "best_single_source",
            "dataset_version",
        )
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    test = res["test"]
    cols = [c for c in test.columns if not str(c).startswith(("ci_", "significant_"))]
    sig = [c for c in test.columns if str(c).startswith(("gain_", "ci_", "significant_"))]
    imp = res["feature_importance"]
    sel_cols = [f"ndcg@{k}", f"ndcg_graded@{k}", f"recall@{k}", f"map@{k}", f"hit_rate@{k}"]
    imp = (imp / imp.sum()).rename("gain_share").to_frame() if imp.sum() > 0 else imp.to_frame()
    text = f"""# Model evaluation and learning-to-rank study

**Data:** {source} (dataset version `{res["dataset_version"]}`)

Split: {json.dumps(res["split"])}. Users: {json.dumps(res["users"])}.
Validation users were split once into A (tune the blend's weights, train the ranker) and
B (choose the final model). Test was scored once per model, after the choice.

## 1. Model selection (validation B, top-{k})

{_md(res["selection"][sel_cols])}
**Final model: `{res["final_model"]}`** (highest NDCG@{k} on validation B).

## 2. Test results (top-{k}, same candidate pools for every model)

{_md(test[cols])}
Paired bootstrap on per-user NDCG@{k} (95 % CI) against the best single source chosen on
validation B (`{res["best_single_source"]}`) and against the tuned blend:

{_md(test[sig])}
## 3. LambdaRank

Features: {", ".join(res["features"])}.

Hyperparameters (early stopping on an inner part of A, NDCG@{k}):

{_md(res["ranker_grid"])}
Chosen: `{json.dumps(res["ranker_params"])}`. Feature importance (share of total gain):

{_md(imp)}
## 4. Global vs per-user temporal split

`train_share_after_test_start`: share of training rows dated after the first test row.
A global split has none by construction; a per-user split trains on the future.

{_md(res["split_investigation"].set_index("split"))}
## 5. Rating prediction (a different task)

RMSE / MAE on held-out test ratings of known user-restaurant pairs, clipped to 1..5.
These numbers say how close a predicted star rating is; they do not say whether a top-{k}
list is good, and they are not comparable with section 2.

{_md(res["rating_prediction"])}
Blend weights tuned on A: `{json.dumps({a: round(b, 3) for a, b in res["tuned_weights"].items()})}`
"""
    (out / "report.md").write_text(text, encoding="utf-8")


def _fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate rankers and select the production model.")
    p.add_argument("--sample", type=int)
    p.add_argument("--synthetic", action="store_true", help="run on a generated world")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = get_paths().ensure()
    onboarding = None
    if a.synthetic:
        world = {"n_users": 1500, "n_items": 600, "visits_per_user": 20, "seed": 0}
        inter, rest, onboarding = synthetic_geo_world(**world)
        source, suffix, version = (
            "synthetic (generated; not Yelp)",
            ".synthetic",
            f"synthetic-{_fingerprint(world)}",
        )
    else:
        from hungrezy_ml.data.pipeline import load_processed
        from hungrezy_ml.evaluation.tracking import file_fingerprint

        inter = load_processed("interactions", sample=a.sample, paths=paths)
        rest = load_processed("restaurants", sample=a.sample, paths=paths)
        source = f"yelp processed data (sample={a.sample})"
        suffix = f".sample{a.sample}" if a.sample else ""
        report = paths.data_processed / (
            f"cleaning_report.sample{a.sample}.json" if a.sample else "cleaning_report.json"
        )
        version = file_fingerprint([report]) if report.is_file() else "unknown"
    out = paths.reports / f"ranking_study{suffix}"
    tracker = None
    if not a.no_mlflow:
        from hungrezy_ml.evaluation.mlflow_tracking import MlflowTracker

        tracker = MlflowTracker(paths.reports / "mlflow", experiment="hungrezy-ranking")
    res = run_ranking_study(
        inter,
        rest,
        onboarding,
        k=a.k,
        tracker=tracker,
        dataset_version=version,
        artifact_dir=out / "artifacts",
    )
    write_report(res, out, source, a.k)
    print(res["test"][[f"ndcg@{a.k}", f"recall@{a.k}"]].to_string())
    print(f"final model: {res['final_model']}\nreport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
