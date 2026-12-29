"""Matrix factorisation study: explicit rating models and implicit ranking models.

    uv run python -m hungrezy_ml.evaluation.mf_study [--sample N]   # processed Yelp data
    uv run python -m hungrezy_ml.evaluation.mf_study --synthetic     # generated world

Protocol (chronological, no leakage): train = [.., t1), validation = [t1, t2), test = [t2, ..).
Hyperparameters, SVD rank and early stopping use VALIDATION only; the test window is
scored once, at the end. Only warm pairs (user and restaurant both seen in train) are
scored, because no factor model can embed what it has never seen.

Part 1, EXPLICIT (predict the star rating; RMSE / MAE on all held-out ratings):
    global mean, baseline mu + b_u + b_i, plain MF p.q (frobenius penalty, as written in
    the objective), biased MF (frobenius and weighted-lambda), plain MF with lambda = 0
    (the overfitting demonstration), baseline-imputed truncated SVD (rank chosen on
    validation), and hard / soft-impute SVD.
Part 2, IMPLICIT (rank restaurants; positives = rating >= 4; NDCG / recall / precision on
    the test window with a paired bootstrap against popularity):
    popularity, PureSVD, ALS from scratch, ALS in `implicit`, BPR from scratch, BPR in
    `implicit`. Learning curves use a sampled validation AUC.
Also: learning curves (CSV + PNG), embedding exports, and whether embedding neighbours
share a cuisine more often than random pairs (cuisines are never used in training).

The synthetic world exists to exercise the code end to end. Its numbers describe that
generated data only, never Yelp, and every output says which data it ran on.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.evaluation.cf_study import synthetic_world
from hungrezy_ml.evaluation.evaluate import compare_models
from hungrezy_ml.evaluation.splits import filter_train, partition_by_coldness, temporal_split
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.embeddings import export_embeddings, neighbour_tag_agreement
from hungrezy_ml.recsys.mf import (
    ALSRecommender,
    BPRRecommender,
    ImplicitLibRecommender,
    MatrixFactorization,
    PureSVDRecommender,
    SampledAUC,
    SVDRatingModel,
    baseline_biases,
)
from hungrezy_ml.recsys.popularity import PopularityRecommender

log = logging.getLogger(__name__)


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def _errors(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    if not len(truth):
        return {"rmse": float("nan"), "mae": float("nan")}
    return {
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "mae": float(np.mean(np.abs(pred - truth))),
    }


def _pairs(m: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = m.tocoo()
    return c.row, c.col, c.data.astype(np.float64)


def _curve(**cols: list[float]) -> pd.DataFrame:
    n = max((len(v) for v in cols.values()), default=0)
    data = {k: list(v) + [np.nan] * (n - len(v)) for k, v in cols.items() if len(v)}
    return pd.DataFrame({"epoch": np.arange(1, n + 1), **data})


def run_study(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame | None = None,
    *,
    k: int = 10,
    factors: int = 32,
    svd_ranks: tuple[int, ...] = (5, 10, 20, 50),
    mf_regs: tuple[float, ...] = (0.05, 0.5, 5.0),
    mf_epochs: int = 100,
    als_iterations: int = 15,
    bpr_epochs: int = 50,
    min_user: int = 3,
    min_item: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    split = temporal_split(interactions)
    train_df = filter_train(split.train, min_user=min_user, min_item=min_item)
    enc = IdEncoder.fit(train_df)
    shape = (enc.n_users, enc.n_items)
    tr = enc.transform(train_df)
    val = enc.transform(partition_by_coldness(split.val, train_df).warm)
    test = enc.transform(partition_by_coldness(split.test, train_df).warm)
    r_train, r_val, r_test = (build_matrix(d, *shape) for d in (tr, val, test))
    curves: dict[str, pd.DataFrame] = {}
    seconds: dict[str, float] = {}

    # ---------------------------------------------------------------- part 1: explicit
    vr = r_val.tocoo().data
    tu, ti, tr_true = _pairs(r_test)
    preds: dict[str, np.ndarray] = {}
    mu, bu, bi = baseline_biases(r_train)
    preds["global_mean"] = np.full(len(tr_true), r_train.data.mean() if r_train.nnz else 0.0)
    preds["baseline_mu_bu_bi"] = np.clip(mu + bu[tu] + bi[ti], 1, 5)

    selection = []
    best_models: dict[str, MatrixFactorization] = {}
    best_score: dict[str, float] = {}
    variants = {
        "mf_plain": {"biased": False, "reg_mode": "frobenius"},
        "mf_biased": {"biased": True, "reg_mode": "frobenius"},
        "mf_biased_weighted": {"biased": True, "reg_mode": "weighted"},
    }
    for name, kw in variants.items():
        regs = mf_regs if kw["reg_mode"] == "frobenius" else tuple(r / 50 for r in mf_regs)
        for reg in regs:
            m, secs = _timed(
                lambda kw=kw, reg=reg: MatrixFactorization(
                    factors,
                    epochs=mf_epochs,
                    reg=reg,
                    patience=10,
                    min_epochs=mf_epochs // 3,
                    seed=seed,
                    **kw,
                ).fit(r_train, r_val)
            )
            best_val = float(np.nanmin(m.history_["val_rmse"])) if len(vr) else np.nan
            selection.append(
                {
                    "model": name,
                    "reg": reg,
                    "val_rmse": best_val,
                    "best_epoch": m.best_epoch_,
                    "stopped_early": m.stopped_early_,
                }
            )
            if name not in best_models or best_val < best_score[name]:
                best_models[name], seconds[name], best_score[name] = m, secs, best_val
    for name, m in best_models.items():
        preds[name] = m.predict(tu, ti)
        curves[name] = _curve(
            train_rmse=m.history_["train_rmse"], val_rmse=m.history_.get("val_rmse", [])
        )

    # Overfitting demonstration: no penalty, no early stopping.
    noreg, seconds["mf_plain_no_reg"] = _timed(
        lambda: MatrixFactorization(factors, epochs=mf_epochs, reg=0.0, patience=0, seed=seed).fit(
            r_train, r_val
        )
    )
    preds["mf_plain_no_reg"] = noreg.predict(tu, ti)
    curves["mf_plain_no_reg"] = _curve(
        train_rmse=noreg.history_["train_rmse"], val_rmse=noreg.history_.get("val_rmse", [])
    )

    sweep = []
    max_rank = min(shape) - 1
    for rank in sorted({min(r, max_rank) for r in svd_ranks if r >= 1}):
        m = SVDRatingModel(rank, seed=seed).fit(r_train, r_val)
        sweep.append(
            {
                "rank": rank,
                "train_rmse": m.history_["train_rmse"][-1],
                "val_rmse": m.history_["val_rmse"][-1] if len(vr) else np.nan,
                "sum_sigma_sq": float(np.sum(m.singular_values_**2)),
            }
        )
    sweep_df = pd.DataFrame(sweep)
    best_rank = int(sweep_df.loc[sweep_df["val_rmse"].idxmin(), "rank"]) if len(vr) else factors
    for name, kw in {
        "svd_baseline_imputed": {"impute_iters": 0},
        "svd_hard_impute": {"impute_iters": 10},
        "svd_soft_impute": {"impute_iters": 10, "shrink": 1.0},
    }.items():
        m, seconds[name] = _timed(
            lambda kw=kw: SVDRatingModel(best_rank, seed=seed, **kw).fit(r_train, r_val)
        )
        best_models[name] = m  # type: ignore[assignment]
        preds[name] = m.predict(tu, ti)
        if kw["impute_iters"]:
            curves[name] = _curve(
                train_rmse=m.history_["train_rmse"], val_rmse=m.history_.get("val_rmse", [])
            )
    accuracy = pd.DataFrame({n: _errors(p, tr_true) for n, p in preds.items()}).T
    for n in accuracy.index:
        accuracy.loc[n, "fit_seconds"] = round(seconds.get(n, np.nan), 3)
    accuracy = accuracy.sort_values("rmse")

    # ---------------------------------------------------------------- part 2: implicit
    pos_train = positive_feedback(r_train)
    pos_val = positive_feedback(r_val)
    relevant = positive_feedback(r_test)
    probe = SampledAUC(pos_val, r_train, seed=seed) if pos_val.nnz else None
    alpha, reg = 10.0, 0.1
    specs: dict[str, Callable[[], Any]] = {
        "popularity": lambda: PopularityRecommender("count").fit(pos_train),
        "pure_svd": lambda: PureSVDRecommender(min(factors, max_rank), seed=seed).fit(pos_train),
        "als_scratch": lambda: ALSRecommender(
            factors, iterations=als_iterations, reg=reg, alpha=alpha, seed=seed
        ).fit(pos_train, probe),
        "als_implicit_lib": lambda: ImplicitLibRecommender(
            "als", factors=factors, iterations=als_iterations, reg=reg, alpha=alpha, seed=seed
        ).fit(pos_train, probe),
        "bpr_scratch": lambda: BPRRecommender(factors, epochs=bpr_epochs, seed=seed).fit(
            pos_train, probe
        ),
        "bpr_implicit_lib": lambda: ImplicitLibRecommender(
            "bpr", factors=factors, iterations=bpr_epochs, lr=0.05, reg=0.01, seed=seed
        ).fit(pos_train, probe),
    }
    fitted = {}
    for name, make in specs.items():
        log.info("fitting %s", name)
        fitted[name], seconds[name] = _timed(make)
    pop = np.diff(r_train.tocsc().indptr)
    tags = _cuisine_tags(restaurants, enc)
    board = compare_models(
        fitted,
        relevant,
        seen=r_train,
        ks=(5, k),
        baseline="popularity",
        item_popularity=pop,
        **({"item_tags": tags} if tags is not None else {}),
    )
    for name in board.index:
        board.loc[name, "fit_seconds"] = round(seconds[name], 3)
        board.loc[name, "val_auc_final"] = (
            fitted[name].val_auc_history_[-1]
            if getattr(fitted[name], "val_auc_history_", None)
            else np.nan
        )
    for name in ("als_scratch", "als_implicit_lib"):
        curves[name] = _curve(
            train_loss=fitted[name].loss_history_, val_auc=fitted[name].val_auc_history_
        )
    for name in ("bpr_scratch", "bpr_implicit_lib"):
        curves[name] = _curve(
            train_loss=fitted[name].loss_history_,
            train_auc=fitted[name].auc_history_,
            val_auc=fitted[name].val_auc_history_,
        )

    # ---------------------------------------------------------------- embeddings
    emb_models = {
        "als_scratch": fitted["als_scratch"],
        "als_implicit_lib": fitted["als_implicit_lib"],
        "bpr_scratch": fitted["bpr_scratch"],
        "pure_svd": fitted["pure_svd"],
        "mf_biased": best_models["mf_biased"],
        "svd_baseline_imputed": best_models["svd_baseline_imputed"],
    }
    quality = (
        pd.DataFrame(
            {n: neighbour_tag_agreement(m.item_factors_, tags, k=k) for n, m in emb_models.items()}
        ).T
        if tags is not None
        else pd.DataFrame()
    )
    return {
        "split": split.summary(),
        "n_users": enc.n_users,
        "n_items": enc.n_items,
        "n_train": int(r_train.nnz),
        "n_val_warm": len(vr),
        "n_test_warm": len(tr_true),
        "n_test_positive": int(relevant.nnz),
        "svd_rank_chosen": best_rank,
        "rating_accuracy": accuracy,
        "mf_selection": pd.DataFrame(selection),
        "svd_rank_sweep": sweep_df,
        "ranking": board,
        "embedding_quality": quality,
        "curves": curves,
        "encoder": enc,
        "embedding_models": emb_models,
    }


def _cuisine_tags(restaurants: pd.DataFrame | None, enc: IdEncoder) -> list[set[str]] | None:
    if restaurants is None or "cuisines" not in restaurants:
        return None
    rest = restaurants.set_index("business_id").reindex(enc.item_ids)
    return [set(c) if isinstance(c, list | tuple | np.ndarray) else set() for c in rest["cuisines"]]


def plot_curves(curves: dict[str, pd.DataFrame], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("Explicit models: RMSE (solid = train, dashed = validation)", "rmse"),
        ("Implicit ALS: training loss", "als"),
        ("Implicit models: sampled validation AUC", "val_auc"),
        ("BPR: training loss per sampled triple", "bpr"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (title, kind) in zip(axes.ravel(), panels, strict=True):
        for name, df in curves.items():
            if kind == "rmse" and "train_rmse" in df:
                (line,) = ax.plot(df["epoch"], df["train_rmse"], label=name)
                if "val_rmse" in df:
                    ax.plot(df["epoch"], df["val_rmse"], "--", color=line.get_color())
            elif kind == "als" and name.startswith("als") and "train_loss" in df:
                ax.plot(df["epoch"], df["train_loss"], label=name)
            elif kind == "val_auc" and "val_auc" in df:
                ax.plot(df["epoch"], df["val_auc"], label=name)
            elif kind == "bpr" and name.startswith("bpr") and "train_loss" in df:
                ax.plot(df["epoch"], df["train_loss"], label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch / iteration")
        if ax.lines:
            ax.legend(fontsize=7)
    if any("train_loss" in df and n.startswith("als") for n, df in curves.items()):
        axes[0, 1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _md(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "_none_\n"
    d = df.copy()
    head = [d.index.name or ""] + [str(c) for c in d.columns]
    rows = []
    for idx, row in d.iterrows():
        cells = [str(idx)]
        for v in row:
            cells.append(f"{v:.{digits}f}" if isinstance(v, float) and np.isfinite(v) else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *rows]) + "\n"


def write_report(res: dict[str, Any], out: Path, source: str, k: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key in ("rating_accuracy", "mf_selection", "svd_rank_sweep", "ranking"):
        res[key].to_csv(out / f"{key}.csv", index=key in ("rating_accuracy", "ranking"))
    if not res["embedding_quality"].empty:
        res["embedding_quality"].to_csv(out / "embedding_quality.csv")
    long = pd.concat(
        [
            df.melt(id_vars="epoch", var_name="metric").assign(model=name)
            for name, df in res["curves"].items()
        ],
        ignore_index=True,
    )
    long.dropna(subset=["value"]).to_csv(out / "curves.csv", index=False)
    plot_curves(res["curves"], out / "curves.png")
    enc: IdEncoder = res["encoder"]
    for name, m in res["embedding_models"].items():
        export_embeddings(
            enc.user_ids,
            enc.item_ids,
            m.user_factors_,
            m.item_factors_,
            out / "embeddings",
            prefix=name,
        )
    meta = {
        key: res[key]
        for key in (
            "split",
            "n_users",
            "n_items",
            "n_train",
            "n_val_warm",
            "n_test_warm",
            "n_test_positive",
            "svd_rank_chosen",
        )
    }
    (out / "summary.json").write_text(json.dumps({"data": source, **meta}, indent=2))
    rank_cols = [
        c
        for c in (
            f"ndcg@{k}",
            f"recall@{k}",
            f"precision@{k}",
            f"ndcg@{k}_vs_popularity",
            "ci_low",
            "ci_high",
            "significant",
            "coverage",
            "val_auc_final",
            "fit_seconds",
        )
        if c in res["ranking"]
    ]
    text = f"""# Matrix factorisation study

**Data:** {source}

Split (chronological): {json.dumps(meta["split"])}. Users {meta["n_users"]}, restaurants
{meta["n_items"]}, training ratings {meta["n_train"]}; warm validation ratings
{meta["n_val_warm"]}, warm test ratings {meta["n_test_warm"]} ({meta["n_test_positive"]}
positives). Choices below were made on validation; test was scored once.

## Part 1: explicit rating prediction (test RMSE / MAE, lower is better)

A model has to beat `baseline_mu_bu_bi` to be learning anything beyond "this user rates
high, this place is rated high".

{_md(res["rating_accuracy"])}
Regularisation chosen on validation for each MF variant:

{_md(res["mf_selection"].set_index("model"))}
Truncated SVD rank sweep (baseline-imputed; validation RMSE picks the rank,
chosen: {meta["svd_rank_chosen"]}):

{_md(res["svd_rank_sweep"].set_index("rank"))}
## Part 2: implicit top-{k} ranking (test window, positives = rating >= 4)

`ci_low` / `ci_high`: 95 % paired-bootstrap interval of the NDCG@{k} gain over popularity.

{_md(res["ranking"][rank_cols])}
## Embeddings

Do nearest restaurants in embedding space share a cuisine more often than random pairs?
(cuisine labels are never used in training; lift > 1 means behaviour taught it)

{_md(res["embedding_quality"])}
Exported to `embeddings/` (keyed by user_id / business_id).

## Learning curves

![curves](curves.png)

Raw values: `curves.csv`.
"""
    (out / "report.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare matrix factorisation models.")
    p.add_argument("--sample", type=int)
    p.add_argument("--synthetic", action="store_true", help="run on a generated world")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--factors", type=int, default=32)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths: ProjectPaths = get_paths().ensure()
    if a.synthetic:
        inter, rest = synthetic_world()
        source = "synthetic (generated; not Yelp)"
        suffix = ".synthetic"
    else:
        from hungrezy_ml.data.pipeline import load_processed

        inter = load_processed("interactions", sample=a.sample, paths=paths)
        rest = load_processed("restaurants", sample=a.sample, paths=paths)
        source = f"yelp processed data (sample={a.sample})"
        suffix = f".sample{a.sample}" if a.sample else ""
    res = run_study(inter, rest, k=a.k, factors=a.factors)
    out = paths.reports / f"mf_study{suffix}"
    write_report(res, out, source, a.k)
    print(f"data: {source}\n")
    print(res["rating_accuracy"].round(4).to_string())
    print()
    cols = [c for c in (f"ndcg@{a.k}", f"recall@{a.k}", "val_auc_final") if c in res["ranking"]]
    print(res["ranking"][cols].round(4).to_string())
    print(f"\nreport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
