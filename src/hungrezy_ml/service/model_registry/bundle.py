"""Versioned model bundles: everything the service needs, saved and loaded as one unit.

Layout:  models/<version>/bundle.joblib + models/<version>/metadata.json
metadata.json holds the version, creation time, dataset fingerprint, model parameters,
offline metrics and the bundle's sha256. `load_bundle` checks the hash BEFORE unpickling:
a corrupted or swapped file fails loudly instead of serving wrong recommendations.

Security: joblib/pickle can run code when loading. Only load bundles this pipeline built
(the hash check guards against accidental corruption, not against a malicious author).

Build:  uv run python -m hungrezy_ml.service.model_registry.bundle [--sample N] [--version v1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml import __version__
from hungrezy_ml.config import get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.nlp.semantic import LsaEmbedder, SemanticIndex
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.content import ContentBasedRecommender, cuisine_similarity, item_documents
from hungrezy_ml.recsys.context import DEFAULT_TAU_KM
from hungrezy_ml.recsys.hybrid_engine import HybridConfig
from hungrezy_ml.recsys.knn import ItemKNNRecommender
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.recsys.popularity import (
    CheckinFeatures,
    PopularityRecommender,
    checkin_features,
)
from hungrezy_ml.recsys.signals import (
    SignalConfig,
    build_signal_matrices,
    collect_events,
    extend_encoder,
)

log = logging.getLogger(__name__)

ITEM_COLUMNS = [
    "business_id",
    "name",
    "city",
    "state",
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "price_range",
    "cuisines",
]
DEFAULT_WEIGHTS = {"als": 0.5, "content": 0.3, "popularity": 0.2}
# Bump when the ModelBundle layout changes in a way old code cannot serve.
#   1: original layout;  2: adds the item-KNN source and the hybrid config (both optional)
BUNDLE_FORMAT = 2
SUPPORTED_FORMATS = frozenset({1, 2})
# Libraries whose pickled objects live inside a bundle: a major-version change can make a
# bundle unloadable or subtly different, so their versions are recorded and compared.
PICKLED_LIBRARIES = ("numpy", "scipy", "pandas", "scikit-learn", "joblib")


def library_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in PICKLED_LIBRARIES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover
            out[name] = "missing"
    return out


@dataclass
class ModelBundle:
    version: str
    created_at: str
    user_ids: list[str]
    items: pd.DataFrame  # one row per item, in matrix column order
    train: sp.csr_matrix  # explicit U x I (used to exclude already-visited places)
    popularity: PopularityRecommender
    content: ContentBasedRecommender
    als: ALSRecommender
    cuisine_sim: pd.DataFrame
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    dataset_fingerprint: str | None = None
    # Optional parts, added later: bundles saved before they existed load with None.
    blocked: sp.csr_matrix | None = None  # pairs whose latest action was negative
    checkins: CheckinFeatures | None = None
    semantic: SemanticIndex | None = None  # free-text search
    sentiment: pd.DataFrame | None = None  # review aspect profiles, in item order
    knn: ItemKNNRecommender | None = None  # item-based CF source of the hybrid engine
    hybrid: dict[str, Any] | None = None  # HybridConfig.as_dict(); None = defaults

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def metadata(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "bundle_format": BUNDLE_FORMAT,
            "package_version": __version__,
            "library_versions": library_versions(),
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_interactions": int(self.train.nnz),
            "weights": self.weights,
            "params": self.params,
            "metrics": self.metrics,
            "dataset_fingerprint": self.dataset_fingerprint,
        }


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_last_stamp_us = 0
_stamp_lock = threading.Lock()


def new_version() -> str:
    """A time-sortable, unique version name: v<UTC timestamp to the microsecond>-<random>.

    latest_version() picks the lexicographically greatest name, so names must sort in
    creation order. The wall clock alone does not guarantee that: on Windows it can tick
    in steps of milliseconds, giving two quick builds the same timestamp. Within a process
    the stamp is therefore forced to increase by at least 1 microsecond per call. The
    random suffix keeps names from separate processes distinct.
    """
    global _last_stamp_us
    with _stamp_lock:
        _last_stamp_us = max(time.time_ns() // 1_000, _last_stamp_us + 1)
        stamp = _EPOCH + timedelta(microseconds=_last_stamp_us)
    return f"v{stamp:%Y%m%d%H%M%S%f}-{uuid.uuid4().hex[:6]}"


def data_fingerprint(*frames: pd.DataFrame | None) -> str:
    """Content hash of the training data (row order and column order ignored).

    Recorded in every bundle's metadata so a model can be traced to the exact data that
    trained it, wherever the parquet files live.
    """
    h = hashlib.sha256()
    for f in frames:
        if f is None:
            h.update(b"<none>")
            continue
        cols = sorted(map(str, f.columns))
        g = f.copy()
        g.columns = list(map(str, g.columns))
        g = g[cols]
        for c in cols:  # unhashable cells (lists, dicts) as canonical text
            if g[c].dtype == object:
                g[c] = g[c].map(
                    lambda v: (
                        json.dumps(v, sort_keys=True, default=str)
                        if isinstance(v, (list, dict, tuple, set, np.ndarray))
                        else v
                    )
                )
        rows = np.sort(pd.util.hash_pandas_object(g, index=False).to_numpy())
        h.update(json.dumps(cols).encode())
        h.update(rows.tobytes())
    return h.hexdigest()[:16]


def build_bundle(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame,
    *,
    version: str | None = None,
    als_factors: int = 64,
    als_iterations: int = 15,
    weights: dict[str, float] | None = None,
    metrics: dict[str, Any] | None = None,
    dataset_fingerprint: str | None = None,
    seed: int = 0,
    als_reg: float = 0.1,
    als_alpha: float = 10.0,
    implicit_events: pd.DataFrame | None = None,
    app_events: pd.DataFrame | None = None,
    checkins: pd.DataFrame | None = None,
    signal_config: SignalConfig | None = None,
    sentiment: pd.DataFrame | None = None,
    semantic_dim: int | None = 128,
    hybrid_config: HybridConfig | None = None,
    tau_km: float = DEFAULT_TAU_KM,
    knn_neighbours: int = 50,
) -> ModelBundle:
    """Train the serving models on ALL interactions (model choice was made offline).

    With `signal_config`, ALS learns from ratings, tips and app events combined (see
    recsys/signals.py); without it, from positive ratings only. `checkins` adds visit
    popularity and hour-of-day profiles. `sentiment` (restaurant_sentiment.parquet) adds
    review aspects to explanations and search. `semantic_dim=None` skips the search index.
    `hybrid_config` and `tau_km` (distance decay, km) come from the hybrid study; the
    item-KNN model is the hybrid's collaborative source.
    """
    inter = interactions[interactions["business_id"].isin(restaurants["business_id"])]
    enc = IdEncoder.fit(inter)
    # The catalogue includes restaurants with no interactions yet: content and popularity
    # can still recommend them (item cold start), CF scores them as 0.
    item_ids = pd.Index(
        sorted(set(enc.item_ids) | set(restaurants["business_id"])), name="business_id"
    )
    enc = IdEncoder(user_ids=enc.user_ids, item_ids=item_ids)
    blocked = None
    if signal_config is not None:
        events = collect_events(inter, implicit_events, app_events)
        # Everything is "before" a cutoff just after the newest event; decay counts from it.
        cutoff = events["ts"].max() + pd.Timedelta(milliseconds=1)
        enc = extend_encoder(enc, events, cutoff)
        signals = build_signal_matrices(events, enc, cutoff=cutoff, config=signal_config)
        als_input, blocked = signals.strength, signals.blocked
    tr = enc.transform(inter)
    explicit = build_matrix(tr, enc.n_users, enc.n_items)
    if signal_config is None:
        als_input = positive_feedback(explicit)

    items = restaurants.set_index("business_id").loc[item_ids].reset_index()
    for c in ITEM_COLUMNS:
        if c not in items:
            items[c] = None
    items = items[ITEM_COLUMNS].reset_index(drop=True)

    sent = None
    if sentiment is not None:
        sent = sentiment.set_index("business_id").reindex(item_ids).reset_index()
    semantic = None
    if semantic_dim is not None:
        full = restaurants.set_index("business_id").loc[item_ids].reset_index()
        extra = None
        if sent is not None:
            from hungrezy_ml.recsys.explain import aspect_highlights, aspect_means

            means = aspect_means(sent)
            extra = [
                " ".join(f"great {a}" for a, _, _ in aspect_highlights(r, means))
                for _, r in sent.iterrows()
            ]
        semantic = SemanticIndex(LsaEmbedder(dim=semantic_dim, seed=seed)).fit(full, extra)

    popularity = PopularityRecommender("bayesian").fit(explicit)
    content = ContentBasedRecommender(item_documents(items)).fit(explicit)
    als = ALSRecommender(
        factors=als_factors, iterations=als_iterations, reg=als_reg, alpha=als_alpha, seed=seed
    ).fit(als_input)
    knn = ItemKNNRecommender(knn_neighbours, implicit=True, alpha=0.0, shrinkage=10.0).fit(
        als_input
    )
    params: dict[str, Any] = {
        "tau_km": tau_km,
        "knn_neighbours": knn_neighbours,
        "als_factors": als_factors,
        "als_iterations": als_iterations,
        "als_reg": als_reg,
        "als_alpha": als_alpha,
        "seed": seed,
        "signals": signal_config.as_dict() if signal_config else None,
    }
    return ModelBundle(
        version=version or new_version(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        user_ids=list(enc.user_ids),
        items=items,
        train=explicit,
        popularity=popularity,
        content=content,
        als=als,
        cuisine_sim=cuisine_similarity(items, min_restaurants=1),
        weights=weights or dict(DEFAULT_WEIGHTS),
        params=params,
        metrics=metrics or {},
        dataset_fingerprint=dataset_fingerprint
        or data_fingerprint(interactions, restaurants, implicit_events, app_events, checkins),
        blocked=blocked,
        checkins=checkin_features(checkins, item_ids) if checkins is not None else None,
        semantic=semantic,
        sentiment=sent,
        knn=knn,
        hybrid=(hybrid_config or HybridConfig()).as_dict(),
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_bundle(bundle: ModelBundle, models_dir: Path) -> Path:
    out = Path(models_dir) / bundle.version
    if out.exists():
        raise FileExistsError(f"{out} already exists; versions are immutable")
    out.mkdir(parents=True)
    path = out / "bundle.joblib"
    joblib.dump(bundle, path, compress=3)
    meta = bundle.metadata() | {"sha256": _sha256(path)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out


class BundleIntegrityError(RuntimeError):
    pass


def latest_version(models_dir: Path) -> Path:
    dirs = sorted(p for p in Path(models_dir).iterdir() if (p / "metadata.json").is_file())
    if not dirs:
        raise FileNotFoundError(f"no model bundles in {models_dir}")
    return dirs[-1]


def load_bundle(version_dir: Path) -> ModelBundle:
    version_dir = Path(version_dir)
    meta = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))
    path = version_dir / "bundle.joblib"
    if _sha256(path) != meta.get("sha256"):
        raise BundleIntegrityError(f"{path} does not match the sha256 in metadata.json")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise BundleIntegrityError("file does not contain a ModelBundle")
    return bundle


def main(argv: list[str] | None = None) -> int:
    from hungrezy_ml.data.pipeline import load_processed

    p = argparse.ArgumentParser(description="Train and save a serving model bundle.")
    p.add_argument("--sample", type=int)
    p.add_argument("--version")
    p.add_argument("--factors", type=int, default=64)
    p.add_argument(
        "--signals", action="store_true", help="train ALS on ratings + tips + app events"
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = get_paths().ensure()
    inter = load_processed("interactions", sample=a.sample, paths=paths)
    rest = load_processed("restaurants", sample=a.sample, paths=paths)
    extra: dict[str, Any] = {}
    if a.signals:
        from hungrezy_ml.data.app_events import load_app_events

        extra["implicit_events"] = load_processed("implicit_events", sample=a.sample, paths=paths)
        extra["app_events"] = load_app_events(paths)
        extra["signal_config"] = SignalConfig()
    try:
        extra["checkins"] = load_processed("checkins", sample=a.sample, paths=paths)
    except FileNotFoundError:
        log.warning("checkins.parquet not found: no visit popularity or time-of-day profile")
    suffix = f".sample{a.sample}" if a.sample else ""
    sentiment_path = paths.data_processed / f"restaurant_sentiment{suffix}.parquet"
    if sentiment_path.is_file():
        extra["sentiment"] = pd.read_parquet(sentiment_path)
    else:
        log.warning("%s not found: explanations without review aspects", sentiment_path.name)
    b = build_bundle(inter, rest, version=a.version, als_factors=a.factors, **extra)
    out = save_bundle(b, paths.models)
    log.info("saved %s (%d users, %d items)", out, b.n_users, b.n_items)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ModelBundle",
    "build_bundle",
    "data_fingerprint",
    "latest_version",
    "load_bundle",
    "np",
    "save_bundle",
]
