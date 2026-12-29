"""Hybrid engine study: sources vs blends, normalisation, missing scores, MMR, cold start.

    uv run python -m hungrezy_ml.evaluation.hybrid_study [--sample N]   # processed Yelp data
    uv run python -m hungrezy_ml.evaluation.hybrid_study --synthetic     # generated world

Protocol: chronological train / validation / test. Every model, the popularity prior,
each user's "home" (median of their training restaurants) and the percentile references
are fitted on TRAIN. Weights, normalisation, missing policy and tau are chosen on
VALIDATION. The test window is scored once per configuration.

Questions:
  1. Does the blend beat its best single source? (NDCG / recall @k, paired bootstrap)
  2. Which normalisation (min-max, rank, percentile) and which missing-score policy?
  3. Distance: what tau do users' actual trips imply, and which decay shape ranks best?
  4. MMR: how much relevance does each step of diversity cost, and how many
     near-duplicate pairs (similarity >= 0.8) does it remove?
  5. Cold start: new users with onboarding answers, sparse users (credibility shrinkage
     on / off), and new restaurants (can they be recommended at all?).

The synthetic world exists to exercise the code; its numbers describe generated data
only, never Yelp, and every output says which data it ran on.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.config import get_paths
from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.evaluation import metrics as M
from hungrezy_ml.evaluation.splits import filter_train, temporal_split
from hungrezy_ml.recsys.base import build_matrix, positive_feedback
from hungrezy_ml.recsys.candidates import (
    CollaborativeSource,
    ContentSource,
    CuisineFeature,
    GeoSource,
    MatrixFactorizationSource,
    PopularitySource,
    PriceFeature,
    RatingFeature,
    UserContext,
)
from hungrezy_ml.recsys.content import ContentBasedRecommender, item_documents
from hungrezy_ml.recsys.context import (
    DEFAULT_TAU_KM,
    distance_decay,
    estimate_tau,
    fit_distance_decay,
    haversine_km,
    home_location,
    pairwise_similarity,
    rating_score,
    recency_weights,
)
from hungrezy_ml.recsys.hybrid_engine import (
    CORE,
    DEFAULT_WEIGHTS,
    HybridConfig,
    HybridRecommender,
    evaluate_weights,
    tune_weights,
    tuning_data,
)
from hungrezy_ml.recsys.knn import ItemKNNRecommender
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.recsys.normalization import PercentileNormalizer
from hungrezy_ml.recsys.popularity import PopularityRecommender

log = logging.getLogger(__name__)

CUISINES = ["Pizza", "Sushi", "Mexican", "Indian", "Burgers", "Thai", "Vegan", "BBQ"]
CITIES = [(39.95, -75.16), (36.16, -86.78), (27.95, -82.46)]
KM_PER_DEG = 111.0


def synthetic_geo_world(
    n_users: int = 1500,
    n_items: int = 600,
    visits_per_user: int = 20,
    tau_km: float = 3.0,
    seed: int = 0,
    taste_boost: float = 6.0,
    quality_coef: float = 0.5,
    price_boost: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Users and restaurants in 3 cities; visits favour taste, quality, price and proximity.

    P(visit i) ~ taste_boost^[taste match] * e^(quality_coef quality)
                 * price_boost^[price match] * exp(-d / tau_km)
    Each user's visits are sequential choices among places not visited yet, in time order.
    10 % of restaurants open in the last tenth of the timeline (new restaurants), 10 % of
    users join in the last 4 % (new users) and declare their cuisine and price in onboarding.
    `stars` / `review_count` describe ALL visits, like Yelp's end-of-dataset snapshot:
    offline evaluation must not use them (the study recomputes them from training data).
    Returns (interactions, restaurants, onboarding answers).
    """
    rng = np.random.default_rng(seed)
    t0, span_h = pd.Timestamp("2019-01-01"), 3 * 365 * 24
    city_i = rng.integers(0, len(CITIES), n_items)
    lat = np.array([CITIES[c][0] for c in city_i]) + rng.normal(0, 0.04, n_items)
    lon = np.array([CITIES[c][1] for c in city_i]) + rng.normal(0, 0.05, n_items)
    taste_i = rng.integers(0, len(CUISINES), n_items)
    label = np.where(rng.random(n_items) < 0.8, taste_i, rng.integers(0, len(CUISINES), n_items))
    price_i = rng.integers(1, 5, n_items)
    quality = rng.normal(0, 1, n_items)
    late_item = rng.random(n_items) < 0.1
    open_h = np.where(late_item, rng.integers(int(0.9 * span_h), span_h, n_items), 0)
    names = [f"Place {i}" for i in range(n_items)]
    for i in rng.choice(n_items, 12, replace=False):  # a few chains: same name, same city
        names[i] = f"Chain {city_i[i]}"

    city_u = rng.integers(0, len(CITIES), n_users)
    home = np.array([CITIES[c] for c in city_u]) + rng.normal(0, 0.03, (n_users, 2))
    taste_u = rng.integers(0, len(CUISINES), n_users)
    price_u = rng.integers(1, 5, n_users)
    late_user = rng.random(n_users) < 0.1
    rows = []
    for u in range(n_users):
        d = haversine_km(home[u, 0], home[u, 1], lat, lon)
        w = (
            np.where(taste_i == taste_u[u], taste_boost, 1.0)
            * np.exp(quality_coef * quality)
            * np.where(price_i == price_u[u], price_boost, 1.0)
            * np.exp(-d / tau_km)
        )
        lo = int(0.96 * span_h) if late_user[u] else 0
        # Sequential choices (Plackett-Luce): the k-th visit is drawn from the places not yet
        # visited, and the visits happen in that order in time.
        hours = np.sort(rng.integers(lo, span_h, visits_per_user))
        avail = np.ones(n_items, dtype=bool)
        for h in hours:
            p = w * avail * (open_h <= h)
            if p.sum() <= 0:
                break
            i = int(rng.choice(n_items, p=p / p.sum()))
            avail[i] = False
            match = taste_i[i] == taste_u[u]
            r = int(np.clip(round(rng.normal(3.0 + 1.2 * match + 0.4 * quality[i], 0.7)), 1, 5))
            ts = t0 + pd.Timedelta(hours=int(h))
            rows.append((f"u{u}", f"b{i}", r, ts, ts, 1))
    inter = pd.DataFrame(
        rows, columns=["user_id", "business_id", "rating", "first_ts", "last_ts", "n_reviews"]
    )
    inter["rating"] = inter["rating"].astype("int8")
    counts = inter.groupby("business_id").size()
    stars = inter.groupby("business_id")["rating"].mean()
    restaurants = pd.DataFrame(
        {
            "business_id": [f"b{i}" for i in range(n_items)],
            "name": names,
            "city": [f"City {c}" for c in city_i],
            "latitude": lat,
            "longitude": lon,
            "cuisines": [[CUISINES[c]] for c in label],
            "price_range": price_i.astype(float),
            "stars": [
                round(2 * stars[f"b{i}"]) / 2 if f"b{i}" in stars.index else np.nan
                for i in range(n_items)
            ],
            "review_count": [int(counts.get(f"b{i}", 0)) for i in range(n_items)],
            "is_open": 1,
        }
    )
    onboarding = pd.DataFrame(
        {
            "user_id": [f"u{u}" for u in range(n_users)],
            "cuisines": [[CUISINES[taste_u[u]]] for u in range(n_users)],
            "price_levels": [[int(price_u[u])] for u in range(n_users)],
            "home_lat": home[:, 0],
            "home_lon": home[:, 1],
            "late_joiner": late_user,
        }
    )
    return inter, restaurants, onboarding


# ------------------------------------------------------------------------- setup


def _positives_by_user(df: pd.DataFrame, enc_items: pd.Index) -> dict[str, np.ndarray]:
    pos = df[df["rating"] >= 4]
    idx = enc_items.get_indexer(pos["business_id"])
    keep = idx >= 0
    out: dict[str, list[int]] = {}
    for u, i in zip(pos["user_id"].to_numpy()[keep], idx[keep], strict=True):
        out.setdefault(u, []).append(int(i))
    return {u: np.unique(v) for u, v in out.items()}


def _metrics(recs: np.ndarray, relevant: list[np.ndarray], n_items: int, k: int, tags) -> dict:
    rel = sp.lil_matrix((len(relevant), n_items))
    for r, items in enumerate(relevant):
        rel[r, items] = 1.0
    rel = rel.tocsr()
    out = M.ranking_metrics(recs, rel, k)
    out["coverage"] = M.catalog_coverage(recs, n_items)
    out["diversity"] = M.intra_list_diversity(recs, tags)
    return out


def _per_user_ndcg(recs: np.ndarray, relevant: list[np.ndarray], n_items: int, k: int):
    rel = sp.lil_matrix((len(relevant), n_items))
    for r, items in enumerate(relevant):
        rel[r, items] = 1.0
    return M.per_user_metrics(recs, rel.tocsr(), k)["ndcg"]


@dataclass
class StudySetting:
    """Everything fitted on TRAIN plus the candidate pools: shared by the hybrid and ranking
    studies, so both rank exactly the same candidates for exactly the same users."""

    split: Any
    train_df: Any
    item_ids: Any
    enc: Any
    n_items: Any
    explicit: Any
    positives: Any
    rest: Any
    tags: Any
    lat: Any
    lon: Any
    content: Any
    knn: Any
    als: Any
    pop: Any
    n_rev: Any
    train_stars: Any
    rating: Any
    homes: Any
    distance_fit: Any
    tau_km: Any
    scorers: Any
    names: Any
    sim_kw: Any
    base: Any
    make: Any
    seen: Any
    pos_tr: Any
    hist: Any
    context: Any
    val_pos: Any
    test_pos: Any
    val_users: Any
    test_users: Any
    val_ctx: Any
    test_ctx: Any
    val_rel: Any
    test_rel: Any
    val_seen: Any
    master: Any
    val_pools: Any
    test_pools: Any
    geo_j: Any
    with_geo: Any
    rank_all: Any
    rng: Any
    refs: Any
    k: Any
    seed: Any


def build_setting(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame,
    onboarding: pd.DataFrame | None = None,
    *,
    k: int = 10,
    factors: int = 32,
    candidates_per_source: int = 100,
    min_user: int = 3,
    min_item: int = 3,
    seed: int = 0,
) -> StudySetting:
    split = temporal_split(interactions)
    train_df = filter_train(split.train, min_user=min_user, min_item=min_item)
    # Catalogue = every restaurant, so places opened after t1 can still be recommended.
    item_ids = pd.Index(sorted(restaurants["business_id"]), name="business_id")
    enc = IdEncoder(user_ids=IdEncoder.fit(train_df).user_ids, item_ids=item_ids)
    n_items = enc.n_items
    tr = enc.transform(train_df)
    explicit = build_matrix(tr, enc.n_users, n_items)
    positives = positive_feedback(explicit)
    rest = restaurants.set_index("business_id").loc[item_ids].reset_index()
    tags = [set(c) if c is not None else set() for c in rest["cuisines"]]
    lat = rest["latitude"].to_numpy(dtype=float)
    lon = rest["longitude"].to_numpy(dtype=float)

    content = ContentBasedRecommender(item_documents(rest)).fit(explicit)
    knn = ItemKNNRecommender(50, implicit=True, alpha=0.0, shrinkage=10.0).fit(positives)
    als = ALSRecommender(factors, iterations=15, seed=seed).fit(positives)
    pop = PopularityRecommender("bayesian").fit(explicit).item_scores_
    # LEAKAGE RULE: the restaurant table's stars / review_count are an end-of-data
    # snapshot that includes the test window. Recompute both from TRAINING ratings only.
    csc = explicit.tocsc()
    n_rev = np.diff(csc.indptr).astype(float)
    sums = np.asarray(csc.sum(axis=0)).ravel()
    train_stars = np.where(n_rev > 0, sums / np.maximum(n_rev, 1), np.nan)
    rating = rating_score(train_stars, n_rev)

    # Homes from TRAIN visits; distance decay fitted on where users went in VALIDATION.
    homes: dict[str, tuple[float, float]] = {}
    for u, g in train_df.groupby("user_id"):
        ii = item_ids.get_indexer(g["business_id"])
        h = home_location(lat[ii], lon[ii])
        if h is not None:
            homes[u] = h
    both = pd.concat([train_df.assign(_val=False), split.val.assign(_val=True)])
    both = both[both["user_id"].isin(homes) & both["business_id"].isin(item_ids)]
    both = both.reset_index(drop=True)
    vi = item_ids.get_indexer(both["business_id"])
    hl = np.array([homes[u] for u in both["user_id"]]) if len(vi) else np.zeros((0, 2))
    is_val = both["_val"].to_numpy(dtype=bool)
    distance_fit: dict[str, Any] = {}
    if is_val.any():
        dv = haversine_km(hl[is_val, 0], hl[is_val, 1], lat[vi[is_val]], lon[vi[is_val]])
        distance_fit["naive"] = estimate_tau(dv)
        strata = np.array([sorted(t)[0] if t else "" for t in tags])
        for kind in ("exponential", "gaussian", "inverse"):
            # Likelihood on validation visits only; training visits only remove places
            # from later choice sets (already visited).
            distance_fit[kind] = fit_distance_decay(
                hl[:, 0],
                hl[:, 1],
                vi,
                lat,
                lon,
                users=both["user_id"].to_numpy(),
                order=pd.to_datetime(both["first_ts"]).to_numpy(),
                strata=strata,
                use=is_val,
                kind=kind,
                seed=seed,
            )
    tau_km = distance_fit["exponential"]["tau_km"] if distance_fit else DEFAULT_TAU_KM

    scorers: dict[str, Any] = {
        "content": ContentSource(content),
        "cf": CollaborativeSource(knn),
        "mf": MatrixFactorizationSource(als),
        "popularity": PopularitySource(pop),
        "geo": GeoSource(lat, lon, tau_km=tau_km),
        "price": PriceFeature(rest["price_range"].to_numpy(float)),
        "cuisine": CuisineFeature(tags),
        "rating": RatingFeature(rating),
    }
    names = list(scorers)
    sim_kw = {
        "n_items": n_items,
        "item_tags": tags,
        "item_factors": als.item_factors_,
        "lat": lat,
        "lon": lon,
        "names": rest["name"].tolist(),
    }
    base = HybridConfig(
        weights={n: DEFAULT_WEIGHTS.get(n, 0.0) for n in names},
        candidates_per_source=candidates_per_source,
    )

    def make(config: HybridConfig, refs=None) -> HybridRecommender:
        # Every config lists every component (zeros allowed), so pools are shared.
        w = {n: config.weights.get(n, 0.0) for n in names}
        return HybridRecommender(scorers, replace(config, weights=w), references=refs, **sim_kw)

    # Contexts for warm users: history = positive TRAIN visits, recency-decayed from t1.
    seen = {u: item_ids.get_indexer(g["business_id"]) for u, g in train_df.groupby("user_id")}
    pos_tr = train_df[train_df["rating"] >= 4]
    age = (split.t1 - pd.to_datetime(pos_tr["first_ts"])).dt.total_seconds() / 86400
    pos_tr = pos_tr.assign(w=recency_weights(age.to_numpy(), 180.0))
    hist = {
        u: (item_ids.get_indexer(g["business_id"]), g["w"].to_numpy())
        for u, g in pos_tr.groupby("user_id")
    }
    onb = onboarding.set_index("user_id") if onboarding is not None else None

    def context(u: str, *, cold: bool = False) -> UserContext:
        if cold:
            cuis, price, loc = [], [], None
            if onb is not None and u in onb.index:
                cuis = list(onb.loc[u, "cuisines"])
                price = list(onb.loc[u, "price_levels"])
                loc = (float(onb.loc[u, "home_lat"]), float(onb.loc[u, "home_lon"]))
            return UserContext(cuisines=cuis, price_levels=price, location=loc)
        items, w = hist.get(u, (np.zeros(0, np.int64), np.zeros(0)))
        return UserContext(
            user_idx=int(enc.user_ids.get_loc(u)),
            history_items=items,
            history_weights=w,
            location=homes.get(u),
            exclude_items=seen.get(u),
        )

    val_pos = _positives_by_user(split.val, item_ids)
    test_pos = _positives_by_user(split.test, item_ids)
    val_users = sorted(u for u in val_pos if u in seen)
    test_users = sorted(u for u in test_pos if u in seen)
    val_ctx = [context(u) for u in val_users]
    # At test time the validation-period visits are known too: never recommend them back.
    val_seen = {u: item_ids.get_indexer(g["business_id"]) for u, g in split.val.groupby("user_id")}
    test_ctx = [
        replace(c, exclude_items=np.r_[c.exclude_items, val_seen.get(u, [])])
        for u, c in ((u, context(u)) for u in test_users)
    ]
    val_rel, test_rel = [val_pos[u] for u in val_users], [test_pos[u] for u in test_users]

    # Pools are built ONCE per user (all sources nominate) and reused by every config.
    master = make(base)
    log.info("building candidate pools")
    val_pools = [master.pool(c) for c in val_ctx]
    test_pools = [master.pool(c) for c in test_ctx]
    geo_j = master.names_.index("geo")

    def with_geo(pools, ctxs, kind: str, tau: float):
        out = []
        for (pool, raw), c in zip(pools, ctxs, strict=True):
            r = raw.copy()
            if c.location is not None and len(pool):
                d = haversine_km(c.location[0], c.location[1], lat[pool.items], lon[pool.items])
                r[:, geo_j] = distance_decay(d, tau, kind)  # type: ignore[arg-type]
            out.append((pool, r))
        return out

    def rank_all(h: HybridRecommender, ctxs, pools, lam=None) -> np.ndarray:
        recs = np.full((len(ctxs), k), -1, dtype=np.int64)
        for r, (c, (pool, raw)) in enumerate(zip(ctxs, pools, strict=True)):
            items = h.rank_pool(c, pool, raw, k, mmr_lambda=lam).items
            recs[r, : items.size] = items
        return recs

    # Percentile references: each component's scores for a sample of TRAIN users.
    rng = np.random.default_rng(seed)
    sample = rng.choice(np.array(sorted(seen)), size=min(100, len(seen)), replace=False)
    refs = {}
    for name, sc in scorers.items():
        vals = [sc.scores(context(str(u))) for u in sample]
        vals = [v[np.isfinite(v)] for v in vals if v is not None]
        if vals and sum(v.size for v in vals):
            refs[name] = PercentileNormalizer(seed=seed).fit(np.concatenate(vals))

    return StudySetting(
        split=split,
        train_df=train_df,
        item_ids=item_ids,
        enc=enc,
        n_items=n_items,
        explicit=explicit,
        positives=positives,
        rest=rest,
        tags=tags,
        lat=lat,
        lon=lon,
        content=content,
        knn=knn,
        als=als,
        pop=pop,
        n_rev=n_rev,
        train_stars=train_stars,
        rating=rating,
        homes=homes,
        distance_fit=distance_fit,
        tau_km=tau_km,
        scorers=scorers,
        names=names,
        sim_kw=sim_kw,
        base=base,
        make=make,
        seen=seen,
        pos_tr=pos_tr,
        hist=hist,
        context=context,
        val_pos=val_pos,
        test_pos=test_pos,
        val_users=val_users,
        test_users=test_users,
        val_ctx=val_ctx,
        test_ctx=test_ctx,
        val_rel=val_rel,
        test_rel=test_rel,
        val_seen=val_seen,
        master=master,
        val_pools=val_pools,
        test_pools=test_pools,
        geo_j=geo_j,
        with_geo=with_geo,
        rank_all=rank_all,
        rng=rng,
        refs=refs,
        k=k,
        seed=seed,
    )


def run_study(
    interactions: pd.DataFrame,
    restaurants: pd.DataFrame,
    onboarding: pd.DataFrame | None = None,
    *,
    k: int = 10,
    factors: int = 32,
    candidates_per_source: int = 100,
    grid_step: float = 0.1,
    min_user: int = 3,
    min_item: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    st = build_setting(
        interactions,
        restaurants,
        onboarding,
        k=k,
        factors=factors,
        candidates_per_source=candidates_per_source,
        min_user=min_user,
        min_item=min_item,
        seed=seed,
    )
    split = st.split
    item_ids = st.item_ids
    enc = st.enc
    n_items = st.n_items
    tags = st.tags
    lat = st.lat
    lon = st.lon
    n_rev = st.n_rev
    distance_fit = st.distance_fit
    tau_km = st.tau_km
    scorers = st.scorers
    base = st.base
    make = st.make
    seen = st.seen
    pos_tr = st.pos_tr
    context = st.context
    test_pos = st.test_pos
    test_users = st.test_users
    val_ctx = st.val_ctx
    test_ctx = st.test_ctx
    val_rel = st.val_rel
    test_rel = st.test_rel
    val_pools = st.val_pools
    test_pools = st.test_pools
    with_geo = st.with_geo
    rank_all = st.rank_all
    rng = st.rng
    refs = st.refs

    # ---------------------------------------------- 2. normalisation x missing policy
    tuned: dict[str, dict] = {}
    selection_rows = []
    for norm in ("minmax", "rank", "percentile"):
        for missing in ("typical", "zero", "renormalize"):
            cfg_n = replace(base, normalization=norm, missing=missing)
            data = tuning_data(make(cfg_n, refs), val_ctx, val_rel, pools=val_pools)
            kw = {"k": k, "missing": missing, "sparse_k0": base.sparse_k0, "step": grid_step}
            core_w, _ = tune_weights(data, tune=list(CORE), **kw)
            # Then refine every weight (context features included) by coordinate ascent.
            full_w, _ = tune_weights(data, method="coordinate", start=core_w, **kw)
            v_core = evaluate_weights(data, core_w, k=k, missing=missing)
            v_full = evaluate_weights(data, full_w, k=k, missing=missing)
            best = full_w if v_full >= v_core else core_w
            tuned[f"{norm}/{missing}"] = best
            selection_rows.append(
                {
                    "normalization": norm,
                    "missing": missing,
                    f"val_ndcg@{k}": max(v_full, v_core),
                    f"val_ndcg@{k}_core_only": v_core,
                    "candidate_recall": data.candidate_recall,
                    **{f"w_{n}": round(best.get(n, 0.0), 3) for n in data.names},
                }
            )
    selection = pd.DataFrame(selection_rows).sort_values(f"val_ndcg@{k}", ascending=False)
    norm, missing = selection.iloc[0]["normalization"], selection.iloc[0]["missing"]
    best_cfg = replace(
        base,
        normalization=norm,
        missing=missing,
        weights=tuned[f"{norm}/{missing}"],
    )

    # ---------------------------------------------- 3. distance decay (validation)
    decay_rows = []
    taus = sorted({1.0, 3.0, 5.0, 10.0, round(tau_km, 2)})
    h_best = make(best_cfg, refs)
    for kind in ("exponential", "gaussian", "inverse"):
        for t in taus:
            data = tuning_data(
                h_best, val_ctx, val_rel, pools=with_geo(val_pools, val_ctx, kind, t)
            )
            v = evaluate_weights(data, best_cfg.weights, k=k, missing=best_cfg.missing)
            decay_rows.append({"decay": kind, "tau_km": t, f"val_ndcg@{k}": v})
    decay = pd.DataFrame(decay_rows).sort_values(f"val_ndcg@{k}", ascending=False)
    best_kind, best_tau = decay.iloc[0]["decay"], float(decay.iloc[0]["tau_km"])
    test_pools = with_geo(test_pools, test_ctx, best_kind, best_tau)

    # ---------------------------------------------- 1. single sources vs blends (test)
    rows, recs_by = {}, {}

    def record(name: str, h: HybridRecommender, lam=None) -> np.ndarray:
        recs = rank_all(h, test_ctx, test_pools, lam)
        rows[name], recs_by[name] = _metrics(recs, test_rel, n_items, k, tags), recs
        return recs

    for name in CORE:
        record(f"only_{name}", make(replace(base, weights={name: 1.0})))
    record("hybrid_default", make(base))
    record("hybrid_tuned", make(best_cfg, refs))
    for n_ in ("minmax", "rank", "percentile"):
        cfg = replace(base, normalization=n_, missing="typical", weights=tuned[f"{n_}/typical"])
        record(f"tuned_{n_}", make(cfg, refs))
    ranking = pd.DataFrame(rows).T
    single = [f"only_{n}" for n in CORE]
    best_single = ranking.loc[single, f"ndcg@{k}"].idxmax()
    base_pu = _per_user_ndcg(recs_by[best_single], test_rel, n_items, k)
    for name in ranking.index:
        if name == best_single:
            continue
        ci = M.paired_bootstrap(_per_user_ndcg(recs_by[name], test_rel, n_items, k), base_pu)
        ranking.loc[name, "ndcg_gain_vs_best_single"] = ci["mean_diff"]
        ranking.loc[name, "ci_low"], ranking.loc[name, "ci_high"] = ci["ci_low"], ci["ci_high"]
        ranking.loc[name, "significant"] = ci["significant"]
    ranking = ranking.sort_values(f"ndcg@{k}", ascending=False)

    # ---------------------------------------------- 4. MMR (test)
    h_final = make(best_cfg, refs)
    mmr_rows = []
    for lam in (1.0, 0.9, 0.7, 0.5, 0.3):
        recs = rank_all(h_final, test_ctx, test_pools, lam)
        met = _metrics(recs, test_rel, n_items, k, tags)
        dup = []
        for row in recs:
            row = row[row >= 0]
            if row.size > 1:
                s = pairwise_similarity(row, **h_final.sim_kw)
                dup.append(float(np.mean(s[np.triu_indices(row.size, 1)] >= 0.8)))
        mmr_rows.append(
            {
                "lambda": lam,
                f"ndcg@{k}": met[f"ndcg@{k}"],
                f"recall@{k}": met[f"recall@{k}"],
                "cuisine_diversity": met["diversity"],
                "near_duplicate_pair_share": float(np.mean(dup)) if dup else np.nan,
            }
        )
    mmr = pd.DataFrame(mmr_rows)

    # ---------------------------------------------- 5. cold start (test)
    final_geo = GeoSource(lat, lon, tau_km=best_tau, kind=best_kind)  # type: ignore[arg-type]
    scorers["geo"] = final_geo
    cold_rows = []
    new_users = sorted(u for u in test_pos if u not in seen)
    if new_users:
        nc = [context(u, cold=True) for u in new_users]
        nr = [test_pos[u] for u in new_users]
        variants = {
            "popularity_only": {"popularity": 1.0},
            "popularity_geo": {"popularity": 0.5, "geo": 0.5},
            "onboarding_content_only": {"content": 1.0},
            "hybrid_cold_start": best_cfg.weights,
        }
        for name, w in variants.items():
            h = make(replace(best_cfg, weights=w), refs)
            met = _metrics(h.recommend_many(nc, k), nr, n_items, k, tags)
            cold_rows.append({"segment": "new_user", "variant": name, "users": len(nc), **met})
    # Sparse users, simulated: warm test users with their history cut to the n MOST RECENT
    # positives, scored as app users (no trained row, so the full history cannot leak in).
    # Same users, same targets, so shrinkage on / off is a paired comparison.
    pos_sorted = pos_tr.sort_values("first_ts")
    recent = {u: item_ids.get_indexer(g["business_id"]) for u, g in pos_sorted.groupby("user_id")}
    pick = [u for u in test_users if recent.get(u, np.zeros(0)).size >= 5]
    pick = (
        sorted(rng.choice(np.array(pick), size=min(300, len(pick)), replace=False)) if pick else []
    )
    n_sparse = len(pick)
    for n_hist in (1, 2, 4):
        sc_ = [
            replace(
                context(u),
                user_idx=None,
                history_items=recent[u][-n_hist:],
                history_weights=np.ones(n_hist),
            )
            for u in pick
        ]
        sr = [test_pos[u] for u in pick]
        for name, k0 in (("shrinkage_k0=5", base.sparse_k0), ("no_shrinkage_k0=0", 0.0)):
            h = make(replace(best_cfg, sparse_k0=k0), refs)
            met = _metrics(h.recommend_many(sc_, k), sr, n_items, k, tags)
            cold_rows.append(
                {"segment": f"sparse_user_n={n_hist}", "variant": name, "users": len(sc_), **met}
            )
    new_items = np.flatnonzero(n_rev == 0)
    new_hits = {}
    for name in ("only_mf", "only_cf", "hybrid_tuned"):
        recs = recs_by[name]
        hits = sum(
            int(np.isin(np.intersect1d(row[row >= 0], new_items), rel).sum())
            for row, rel in zip(recs, test_rel, strict=True)
        )
        new_hits[name] = {
            "new_restaurant_slots": int(np.isin(recs[recs >= 0], new_items).sum()),
            "new_restaurant_hits": hits,
        }
    relevant_new = int(sum(np.isin(r, new_items).sum() for r in test_rel))

    return {
        "split": split.summary(),
        "n_users": enc.n_users,
        "n_items": n_items,
        "n_new_items": int(new_items.size),
        "n_test_users": len(test_users),
        "n_new_test_users": len(new_users),
        "n_sparse_test_users": n_sparse,
        "distance_fit": distance_fit,
        "decay_chosen": {"kind": best_kind, "tau_km": best_tau},
        "best_config": best_cfg.as_dict(),
        "best_single_source": best_single,
        "ranking": ranking,
        "selection": selection,
        "decay": decay,
        "mmr": mmr,
        "cold_start": pd.DataFrame(cold_rows),
        "new_restaurants": {"relevant_test_pairs_on_new": relevant_new, **new_hits},
    }


def _md(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "_none_\n"
    head = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = []
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            cells.append(f"{v:.{digits}f}" if isinstance(v, float) and np.isfinite(v) else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *rows]) + "\n"


def write_report(res: dict[str, Any], out: Path, source: str, k: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key in ("ranking", "selection", "decay", "mmr", "cold_start"):
        res[key].to_csv(out / f"{key}.csv", index=key == "ranking")
    meta = {
        key: res[key]
        for key in (
            "split",
            "n_users",
            "n_items",
            "n_new_items",
            "n_test_users",
            "n_new_test_users",
            "n_sparse_test_users",
            "distance_fit",
            "decay_chosen",
            "best_config",
            "best_single_source",
            "new_restaurants",
        )
    }
    (out / "summary.json").write_text(json.dumps({"data": source, **meta}, indent=2, default=str))
    cols = [
        c
        for c in (
            f"ndcg@{k}",
            f"recall@{k}",
            f"precision@{k}",
            "coverage",
            "diversity",
            "ndcg_gain_vs_best_single",
            "ci_low",
            "ci_high",
            "significant",
        )
        if c in res["ranking"]
    ]
    text = f"""# Hybrid engine study

**Data:** {source}

Split: {json.dumps(res["split"])}. Users {res["n_users"]}, restaurants {res["n_items"]}
({res["n_new_items"]} with no training interactions). Test users: {res["n_test_users"]} warm,
{res["n_new_test_users"]} new; {res["n_sparse_test_users"]} warm users re-scored with their
history cut to 1, 2 or 4 recent positives (simulated sparse users).
Everything below was chosen on validation; test was scored once per configuration.

## 1. Single sources vs hybrid (test, top-{k})

Gains and 95 % paired-bootstrap intervals are against the best single source
(`{res["best_single_source"]}`).

{_md(res["ranking"][cols])}
## 2. Normalisation x missing-score policy (validation, tuned weights)

{_md(res["selection"].set_index("normalization"))}
Chosen: `{json.dumps(res["best_config"])}`

## 3. Distance decay

Home = median of each user's training restaurants; validation visits measured from it.
`naive` summarises travel distances (biased as a decay estimate: more restaurants lie
farther away). The choice-model fits (conditional logit, cuisine-stratified,
already-visited places removed) estimate the per-restaurant decay; a higher
mean_log_lik is a better shape. The validation NDCG grid below makes the final choice:
`{json.dumps(res["decay_chosen"])}`.

`{json.dumps(res["distance_fit"], default=str)}`

{_md(res["decay"].set_index("decay"))}
## 4. MMR diversity (test)

{_md(res["mmr"].set_index("lambda"))}
## 5. Cold start (test)

{_md(res["cold_start"].set_index("segment") if not res["cold_start"].empty else res["cold_start"])}
New restaurants: `{json.dumps(res["new_restaurants"])}`
"""
    (out / "report.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate the hybrid recommendation engine.")
    p.add_argument("--sample", type=int)
    p.add_argument("--synthetic", action="store_true", help="run on a generated world")
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = get_paths().ensure()
    onboarding = None
    if a.synthetic:
        inter, rest, onboarding = synthetic_geo_world()
        source, suffix = "synthetic (generated; not Yelp)", ".synthetic"
    else:
        from hungrezy_ml.data.pipeline import load_processed

        inter = load_processed("interactions", sample=a.sample, paths=paths)
        rest = load_processed("restaurants", sample=a.sample, paths=paths)
        source = f"yelp processed data (sample={a.sample}); no onboarding answers"
        suffix = f".sample{a.sample}" if a.sample else ""
    res = run_study(inter, rest, onboarding, k=a.k)
    out = paths.reports / f"hybrid_study{suffix}"
    write_report(res, out, source, a.k)
    print(f"data: {source}\n")
    print(res["ranking"][[f"ndcg@{a.k}", f"recall@{a.k}"]].round(4).to_string())
    print(f"\nreport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
