"""Generate the EDA figures and summary from the processed data.

Run:  uv run python -m hungrezy_ml.eda.report [--sample 10000]

Writes reports/figures/eda_*.png and reports/eda_summary.json. Every number in the
summary is computed from the data on disk at run time; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: works in CI and over SSH
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.pipeline import load_processed
from hungrezy_ml.eda import stats

log = logging.getLogger(__name__)


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def make_figures(restaurants: pd.DataFrame, inter: pd.DataFrame, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    files = []

    fig, ax = plt.subplots(figsize=(7, 4))
    rd = stats.rating_distribution(inter)
    ax.bar(rd.index, rd["share"], color="#4C72B0")
    ax.set(title="Rating distribution", xlabel="stars", ylabel="share of interactions")
    files.append(_save(fig, out / "eda_rating_distribution.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(restaurants["stars"], bins=[x / 2 for x in range(1, 12)], color="#55A868")
    ax.set(title="Restaurant average stars", xlabel="stars", ylabel="restaurants")
    files.append(_save(fig, out / "eda_restaurant_stars.png"))

    fig, ax = plt.subplots(figsize=(8, 6))
    tc = stats.top_cuisines(restaurants, 20)
    ax.barh(tc["cuisine"][::-1], tc["restaurants"][::-1], color="#C44E52")
    ax.set(title="Top 20 cuisines", xlabel="restaurants")
    files.append(_save(fig, out / "eda_top_cuisines.png"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, label in (
        (axes[0], "user_id", "interactions per user"),
        (axes[1], "business_id", "interactions per restaurant"),
    ):
        counts = inter.groupby(col).size()
        ax.hist(counts, bins=50, log=True, color="#8172B2")
        ax.set(title=label, xlabel="count", ylabel="frequency (log)")
    files.append(_save(fig, out / "eda_activity_long_tail.png"))

    fig, ax = plt.subplots(figsize=(7, 4))
    pat = stats.user_rating_patterns(inter)
    if len(pat):
        ax.hist(pat["mean"], bins=40, color="#64B5CD")
    ax.set(title="Mean rating per user (users with >= 5 ratings)", xlabel="mean stars")
    files.append(_save(fig, out / "eda_user_mean_rating.png"))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(restaurants["longitude"], restaurants["latitude"], s=1, alpha=0.3)
    ax.set(title="Restaurant locations", xlabel="longitude", ylabel="latitude")
    files.append(_save(fig, out / "eda_geography.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    stats.interactions_per_year(inter).plot(ax=ax, marker="o")
    ax.set(title="New interactions per year", xlabel="year", ylabel="interactions")
    files.append(_save(fig, out / "eda_interactions_per_year.png"))
    return files


def run_report(paths: ProjectPaths, *, sample: int | None = None) -> dict:
    restaurants = load_processed("restaurants", sample=sample, paths=paths)
    inter = load_processed("interactions", sample=sample, paths=paths)
    files = make_figures(restaurants, inter, paths.figures)
    geo = stats.geographic_distribution(restaurants, 10)
    summary = {
        "sample": sample,
        "sparsity": stats.sparsity(inter),
        "long_tail": stats.long_tail(inter),
        "rating_distribution": stats.rating_distribution(inter)["share"].round(4).to_dict(),
        "activity": stats.activity_summary(inter).round(2).to_dict(),
        "top_cuisines": stats.top_cuisines(restaurants, 10).to_dict("records"),
        "top_states": geo["by_state"].head(10).to_dict("records"),
        "figures": files,
    }
    paths.reports.mkdir(parents=True, exist_ok=True)
    suffix = f".sample{sample}" if sample else ""
    (paths.reports / f"eda_summary{suffix}.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate EDA figures and summary.")
    p.add_argument("--sample", type=int)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = run_report(get_paths().ensure(), sample=args.sample)
    log.info("sparsity: %s", s["sparsity"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
