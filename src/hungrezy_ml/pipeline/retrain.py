"""Scheduled retraining with an automated promotion gate (champion / challenger).

    uv run python -m hungrezy_ml.pipeline.retrain [--sample N] [--tolerance 0.0]

1. Chronological split of the latest processed interactions (train / val / test).
2. Challenger: grid-search ALS hyperparameters on VALIDATION only.
3. Champion: the hyperparameters of the bundle currently in production (if any).
4. Both configurations are retrained on the SAME train split and scored on the SAME test
   window with the same protocol. Comparing against the champion's old stored score would
   be invalid: that score came from an older test window.
5. Gate: promote only if challenger NDCG@k >= champion NDCG@k - tolerance, and sanity
   checks pass (finite metrics, enough evaluation users, non-zero coverage).
6. On promotion: retrain on ALL data with the winning config and save a new immutable
   bundle version, with its offline metrics recorded in metadata.json.
Every decision is written to reports/retrain/<timestamp>.json, promoted or not.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hungrezy_ml.config import ProjectPaths, get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.data.pipeline import load_processed
from hungrezy_ml.evaluation.evaluate import evaluate_model, grid_search
from hungrezy_ml.evaluation.splits import filter_train, partition_by_coldness, temporal_split
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.service.bundle import build_bundle, latest_version, save_bundle

log = logging.getLogger(__name__)

DEFAULT_GRID = {"factors": [32, 64], "reg": [0.05, 0.1], "alpha": [5.0, 10.0]}
DEFAULT_CONFIG = {"factors": 64, "reg": 0.1, "alpha": 10.0}


def _current_config(models_dir: Path) -> dict[str, Any] | None:
    try:
        meta = json.loads((latest_version(models_dir) / "metadata.json").read_text())
    except (FileNotFoundError, OSError):
        return None
    p = meta.get("params", {})
    return {
        "factors": p.get("als_factors", DEFAULT_CONFIG["factors"]),
        "reg": p.get("als_reg", DEFAULT_CONFIG["reg"]),
        "alpha": p.get("als_alpha", DEFAULT_CONFIG["alpha"]),
    }


def _sane(m: dict[str, Any], k: int, min_users: int) -> list[str]:
    problems = []
    if not math.isfinite(m.get(f"ndcg@{k}", float("nan"))):
        problems.append("non-finite NDCG")
    if m.get("n_eval_users", 0) < min_users:
        problems.append(f"only {m.get('n_eval_users', 0)} evaluation users (< {min_users})")
    if m.get("coverage", 0) <= 0:
        problems.append("zero catalogue coverage")
    return problems


def retrain(
    paths: ProjectPaths,
    *,
    sample: int | None = None,
    k: int = 10,
    tolerance: float = 0.0,
    grid: dict[str, list] | None = None,
    iterations: int = 15,
    min_eval_users: int = 20,
    min_user: int = 3,
    min_item: int = 3,
) -> dict[str, Any]:
    inter = load_processed("interactions", sample=sample, paths=paths)
    restaurants = load_processed("restaurants", sample=sample, paths=paths)
    split = temporal_split(inter)
    train_df = filter_train(split.train, min_user=min_user, min_item=min_item)
    enc = IdEncoder.fit(train_df)
    train = positive_feedback(build_matrix(enc.transform(train_df), enc.n_users, enc.n_items))
    seen = build_matrix(enc.transform(train_df), enc.n_users, enc.n_items)

    def relevant(target):
        warm = partition_by_coldness(target, train_df).warm
        return positive_feedback(build_matrix(enc.transform(warm), enc.n_users, enc.n_items))

    val_rel, test_rel = relevant(split.val), relevant(split.test)

    def make(**cfg):
        return ALSRecommender(iterations=iterations, **cfg)

    best, table = grid_search(make, grid or DEFAULT_GRID, train, val_rel, seen=seen, k=k)
    challenger_cfg = {key: (int(v) if key == "factors" else float(v)) for key, v in best.items()}
    champion_cfg = _current_config(paths.models)

    def score(cfg):
        s, _ = evaluate_model(make(**cfg).fit(train), test_rel, seen=seen, ks=(k,))
        return {key: v for key, v in s.items() if key != "model"}

    challenger = score(challenger_cfg)
    champion = score(champion_cfg) if champion_cfg else None
    problems = _sane(challenger, k, min_eval_users)
    beats = champion is None or challenger[f"ndcg@{k}"] >= champion[f"ndcg@{k}"] - tolerance
    promote = beats and not problems

    decision: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split.summary(),
        "k": k,
        "tolerance": tolerance,
        "challenger": {"config": challenger_cfg, "test": challenger},
        "champion": {"config": champion_cfg, "test": champion} if champion_cfg else None,
        "validation_grid": table.to_dict("records"),
        "sanity_problems": problems,
        "promoted": promote,
        "new_version": None,
    }
    if promote:
        bundle = build_bundle(
            inter,
            restaurants,
            als_factors=challenger_cfg["factors"],
            als_iterations=iterations,
            metrics={"offline_test": challenger, "split": split.summary()},
        )
        bundle.als.reg, bundle.als.alpha = challenger_cfg["reg"], challenger_cfg["alpha"]
        bundle.params |= {"als_reg": challenger_cfg["reg"], "als_alpha": challenger_cfg["alpha"]}
        # Refit ALS with the winning reg/alpha on all data (build_bundle used defaults).
        bundle.als.fit(positive_feedback(bundle.train))
        decision["new_version"] = save_bundle(bundle, paths.models).name

    out = paths.reports / "retrain"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{datetime.now(UTC):%Y%m%dT%H%M%S%f}.json").write_text(
        json.dumps(decision, indent=2, default=str), encoding="utf-8"
    )
    log.info("promoted=%s new_version=%s problems=%s", promote, decision["new_version"], problems)
    return decision


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Retrain, evaluate and (maybe) promote a model.")
    p.add_argument("--sample", type=int)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--tolerance", type=float, default=0.0)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    d = retrain(get_paths().ensure(), sample=a.sample, k=a.k, tolerance=a.tolerance)
    return 0 if d["promoted"] or d["champion"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
