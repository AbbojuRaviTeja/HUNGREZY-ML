"""Rankers built from a bundle's hybrid configuration.

    hybrid         the weighted blend with the bundle's tuned weights (recsys/hybrid_engine)
    content        content-based only        (weights {content: 1})
    collaborative  CF + MF only, in the bundle's relative proportion
    personalized   the PRODUCTION ranker: the model chosen offline (docs/evaluation.md). The
                   validation selection picked the tuned weighted blend, so today it is
                   `hybrid`; a bundle can name another ranker without code changes here.

All rankers share the same candidate sources and eligibility rules; they differ only in
how candidates are scored. Single-source rankers do not apply cold-start fallbacks: a
collaborative ranker for a user with no history returns nothing (explicitly reported),
rather than quietly turning into popularity.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from hungrezy_ml.recsys.candidates import Scorer
from hungrezy_ml.recsys.hybrid_engine import HybridConfig, HybridRecommender
from hungrezy_ml.service.repositories.catalog import RestaurantCatalog

Mode = Literal["personalized", "hybrid", "content", "collaborative"]
PRODUCTION_RANKER: Mode = "hybrid"


def _make(scorers, config: HybridConfig, catalog: RestaurantCatalog, bundle) -> HybridRecommender:
    return HybridRecommender(
        scorers,
        config,
        n_items=len(catalog),
        item_tags=catalog.cuisine_sets,
        item_factors=bundle.als.item_factors_,
        lat=catalog.lat,
        lon=catalog.lon,
        names=catalog.names,
    )


def build_rankers(
    bundle, catalog: RestaurantCatalog, scorers: dict[str, Scorer]
) -> dict[Mode, HybridRecommender]:
    cfg = getattr(bundle, "hybrid", None)
    config = HybridConfig(**cfg) if cfg else HybridConfig()
    hybrid = _make(scorers, config, catalog, bundle)
    w = config.weights
    collab = {n: w.get(n, 0.0) for n in ("cf", "mf") if n in scorers}
    if sum(collab.values()) <= 0:
        collab = {n: 1.0 for n in ("cf", "mf") if n in scorers}
    rankers: dict[Mode, HybridRecommender] = {
        "hybrid": hybrid,
        "content": _make(scorers, replace(config, weights={"content": 1.0}), catalog, bundle),
        "collaborative": _make(
            scorers, replace(config, weights=collab, sparse_k0=0.0), catalog, bundle
        ),
    }
    production = (getattr(bundle, "params", None) or {}).get("production_ranker", PRODUCTION_RANKER)
    rankers["personalized"] = rankers.get(production, hybrid)
    return rankers
