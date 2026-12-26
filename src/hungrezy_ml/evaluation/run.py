"""End-to-end offline experiment on the processed data.

Run:  uv run python -m hungrezy_ml.evaluation.run [--sample 10000] [--k 10]

1. Chronological split of interactions (train / val / test).
2. k-core on TRAIN only; ID encoding fitted on train.
3. Every model is fitted on train (explicit or positive feedback, as each needs).
4. All models are evaluated on the warm part of TEST with one protocol; the paired
   bootstrap compares each with the popularity baseline.
5. Results go to reports/experiments/ (tracker) and reports/model_comparison.csv.
Hyperparameter tuning on validation is a separate step (evaluate.grid_search).
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.data.pipeline import load_processed
from hungrezy_ml.evaluation.evaluate import compare_models
from hungrezy_ml.evaluation.splits import filter_train, partition_by_coldness, temporal_split
from hungrezy_ml.evaluation.tracking import ExperimentTracker, file_fingerprint
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.content import ContentBasedRecommender, item_documents
from hungrezy_ml.recsys.knn import ItemKNNRecommender, UserKNNRecommender
from hungrezy_ml.recsys.mf import ALSRecommender, BPRRecommender, PureSVDRecommender
from hungrezy_ml.recsys.popularity import PopularityRecommender

log = logging.getLogger(__name__)


def default_models(item_docs: list[list[str]]):
    """(name, model, needs_positive_feedback). Defaults; tune on validation before trusting."""
    return [
        ("popularity", PopularityRecommender("count"), True),
        ("bayesian", PopularityRecommender("bayesian"), False),
        ("content", ContentBasedRecommender(item_docs), False),
        ("item_knn", ItemKNNRecommender(k=50, shrinkage=10), False),
        ("user_knn", UserKNNRecommender(k=50, shrinkage=10), False),
        ("pure_svd", PureSVDRecommender(factors=50), True),
        ("als", ALSRecommender(factors=64, iterations=15), True),
        ("bpr", BPRRecommender(factors=64, epochs=30), True),
    ]


def run_experiment(
    paths: ProjectPaths,
    *,
    sample: int | None = None,
    k: int = 10,
    min_user: int = 3,
    min_item: int = 3,
    models=None,
) -> pd.DataFrame:
    inter = load_processed("interactions", sample=sample, paths=paths)
    restaurants = load_processed("restaurants", sample=sample, paths=paths)
    split = temporal_split(inter)
    train_df = filter_train(split.train, min_user=min_user, min_item=min_item)
    enc = IdEncoder.fit(train_df)
    tr = enc.transform(train_df)
    test_warm = partition_by_coldness(split.test, train_df).warm
    te = enc.transform(test_warm)
    log.info("split %s | train after k-core %d | warm test %d", split.summary(), len(tr), len(te))

    explicit = build_matrix(tr, enc.n_users, enc.n_items)
    positives = positive_feedback(explicit)
    relevant = positive_feedback(build_matrix(te, enc.n_users, enc.n_items))

    rest = restaurants.set_index("business_id").loc[enc.item_ids].reset_index()
    docs = item_documents(rest)
    tags = [set(c) for c in rest["cuisines"]]
    pop = np.diff(explicit.tocsc().indptr)

    fitted = {}
    for name, model, needs_pos in models or default_models(docs):
        log.info("fitting %s", name)
        fitted[name] = model.fit(positives if needs_pos else explicit)
    board = compare_models(
        fitted,
        relevant,
        seen=explicit,
        ks=(5, k),
        baseline="popularity",
        item_popularity=pop,
        item_tags=tags,
    )

    report = paths.data_processed / (
        f"cleaning_report.sample{sample}.json" if sample else "cleaning_report.json"
    )
    fp = file_fingerprint([report]) if report.is_file() else None
    tracker = ExperimentTracker(paths.reports / "experiments")
    for name, row in board.iterrows():
        tracker.log_run(
            str(name),
            params={
                "k": k,
                "min_user": min_user,
                "min_item": min_item,
                "sample": sample,
                **split.summary(),
            },
            metrics={c: v for c, v in row.items() if pd.notna(v)},
            dataset_fingerprint=fp,
        )
    paths.reports.mkdir(parents=True, exist_ok=True)
    board.to_csv(paths.reports / "model_comparison.csv")
    return board


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train and compare all recommenders offline.")
    p.add_argument("--sample", type=int)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--min-user", type=int, default=3)
    p.add_argument("--min-item", type=int, default=3)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    board = run_experiment(
        get_paths().ensure(), sample=a.sample, k=a.k, min_user=a.min_user, min_item=a.min_item
    )
    print(board.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
