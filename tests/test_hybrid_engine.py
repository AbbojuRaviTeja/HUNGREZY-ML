"""Hybrid engine: normalisation, context signals, candidates, blending, MMR, cold start, tuning."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hungrezy_ml.evaluation.hybrid_study import run_study, synthetic_geo_world, write_report
from hungrezy_ml.recsys.candidates import (
    Candidates,
    CollaborativeSource,
    GeoSource,
    MatrixFactorizationSource,
    PriceFeature,
    Scorer,
    TimeFeature,
    UserContext,
    generate,
    merge_candidates,
)
from hungrezy_ml.recsys.context import (
    cuisine_affinity,
    cuisine_scores,
    distance_decay,
    estimate_tau,
    fit_distance_decay,
    haversine_km,
    home_location,
    mmr_select,
    pairwise_similarity,
    price_compatibility,
    rating_score,
    recency_weights,
)
from hungrezy_ml.recsys.hybrid_engine import (
    HybridConfig,
    HybridRecommender,
    blend,
    credibility,
    effective_weights,
    evaluate_weights,
    fill_typical,
    simplex,
    simplex_grid,
    tune_weights,
    tuning_data,
)
from hungrezy_ml.recsys.normalization import (
    NEUTRAL,
    PercentileNormalizer,
    minmax,
    normalize,
    rank_normalize,
)
from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.model_registry.bundle import build_bundle
from hungrezy_ml.service.schemas.common import RecommendationFilters
from hungrezy_ml.service.services.engine import RecommendationEngine
from test_service import CLOSED, synthetic_data

NAN = np.nan


@pytest.fixture(scope="module")
def engine():
    inter, rest = synthetic_data()
    return RecommendationEngine(
        build_bundle(inter, rest, version="vtest", als_factors=4, als_iterations=10)
    )


@pytest.fixture(scope="module")
def hybrid(engine):
    return engine.hybrid


@pytest.fixture(scope="module")
def num(engine):
    """Restaurant number per row: rows are sorted by id as text (b0, b1, b10, ...)."""
    return np.array([int(b[1:]) for b in engine.bundle.items["business_id"]])


def uid(engine, n):
    return engine.user_index[f"u{n}"]


# ------------------------------------------------------------------ normalisation


def test_minmax_constant_missing_and_rows():
    out = minmax(np.array([[1.0, 3.0, NAN, 2.0], [5.0, 5.0, 5.0, NAN], [NAN] * 4]))
    np.testing.assert_allclose(out[0], [0.0, 1.0, NAN, 0.5])
    np.testing.assert_allclose(out[1], [NEUTRAL, NEUTRAL, NEUTRAL, NAN])  # constant -> 0.5
    assert np.isnan(out[2]).all()  # nothing known stays unknown
    with pytest.raises(ValueError):
        minmax(np.array([1.0, np.inf]))


def test_rank_normalisation_ties_and_single():
    np.testing.assert_allclose(
        rank_normalize(np.array([10.0, 30.0, 30.0, 0.0])), [1 / 3, 5 / 6, 5 / 6, 0.0]
    )
    np.testing.assert_allclose(rank_normalize(np.array([NAN, 7.0])), [NAN, NEUTRAL])


def test_percentile_is_the_mid_distribution_function():
    ref = PercentileNormalizer().fit(np.array([1.0, 2.0, 2.0, 3.0, NAN]))
    # F(x) = (#ref < x + 0.5 #ref == x) / n, n = 4 finite values
    np.testing.assert_allclose(
        ref.transform(np.array([0.0, 1.0, 2.0, 2.5, 9.0, NAN])), [0, 0.125, 0.5, 0.75, 1, NAN]
    )
    with pytest.raises(ValueError):
        PercentileNormalizer().fit(np.array([NAN]))
    with pytest.raises(RuntimeError):
        PercentileNormalizer().transform(np.array([1.0]))
    with pytest.raises(ValueError):
        normalize(np.array([1.0]), "percentile")
    with pytest.raises(ValueError):
        normalize(np.array([1.0]), "softmax")  # type: ignore[arg-type]


def test_percentile_means_the_same_in_every_list():
    rng = np.random.default_rng(0)
    ref = PercentileNormalizer().fit(rng.normal(size=5000))
    # Two lists with the same top score: min-max gives both 1, percentile keeps the meaning.
    a, b = np.array([0.0, 2.0]), np.array([1.9, 2.0])
    assert minmax(a)[1] == minmax(b)[1] == 1.0
    assert ref.transform(a)[0] < 0.6 < ref.transform(b)[0]


# ------------------------------------------------------------------ geography and context


def test_haversine_known_distance_and_symmetry():
    d = haversine_km(39.9526, -75.1652, 40.7128, -74.0060)  # Philadelphia -> New York
    assert d == pytest.approx(129.6, abs=1.0)
    assert haversine_km(40.7128, -74.0060, 39.9526, -75.1652) == pytest.approx(d)
    assert haversine_km(10, 20, 10, 20) == 0.0
    assert haversine_km(0, 0, 0, 180) == pytest.approx(np.pi * 6371.0088)  # antipodal


def test_distance_decay_shapes():
    tau = 4.0
    assert distance_decay(np.array([tau]), tau)[0] == pytest.approx(np.exp(-1))
    assert distance_decay(np.array([tau * np.log(2)]), tau)[0] == pytest.approx(0.5)
    assert distance_decay(np.array([0.0]), tau, "gaussian")[0] == 1.0
    assert distance_decay(np.array([tau]), tau, "inverse")[0] == pytest.approx(0.5)
    assert np.isnan(distance_decay(np.array([NAN]), tau)[0])
    with pytest.raises(ValueError):
        distance_decay(np.array([-1.0]), tau)
    with pytest.raises(ValueError):
        distance_decay(np.array([1.0]), 0.0)


def test_home_location_is_robust_to_one_far_trip():
    lat = np.array([39.95, 39.96, 39.94, 39.95, 51.5])  # four local visits and one to London
    lon = np.array([-75.16, -75.17, -75.15, -75.16, -0.12])
    assert home_location(lat, lon) == pytest.approx((39.95, -75.16))
    assert home_location(lat, lon, weights=np.array([0, 0, 0, 0, 1.0])) == (51.5, -0.12)
    assert home_location(np.array([NAN]), np.array([NAN])) is None


def test_naive_tau_estimates():
    d = np.array([1.0, 2.0, 3.0, NAN])
    est = estimate_tau(d)
    assert est["tau_mle_km"] == pytest.approx(2.0)
    assert est["tau_median_km"] == pytest.approx(2.0 / np.log(2))


def _distance_only_world(tau: float, seed: int = 0):
    inter, rest, onb = synthetic_geo_world(
        n_users=300,
        n_items=300,
        visits_per_user=15,
        tau_km=tau,
        seed=seed,
        taste_boost=1.0,
        quality_coef=0.0,
        price_boost=1.0,
    )
    r, o = rest.set_index("business_id"), onb.set_index("user_id")
    home = o.loc[inter["user_id"], ["home_lat", "home_lon"]].to_numpy()
    return inter, r, home


def test_choice_model_recovers_the_planted_tau():
    inter, r, home = _distance_only_world(3.0)
    vi = r.index.get_indexer(inter["business_id"])
    kw = {
        "item_lat": r["latitude"].to_numpy(),
        "item_lon": r["longitude"].to_numpy(),
        "max_visits": 4500,
    }
    pl = fit_distance_decay(
        home[:, 0],
        home[:, 1],
        vi,
        users=inter["user_id"].to_numpy(),
        order=inter["first_ts"].to_numpy(),
        **kw,
    )
    plain = fit_distance_decay(home[:, 0], home[:, 1], vi, **kw)
    assert pl["tau_km"] == pytest.approx(3.0, rel=0.1)
    assert plain["tau_km"] > pl["tau_km"]  # without removing visited places: biased up
    naive = estimate_tau(
        haversine_km(
            home[:, 0], home[:, 1], r["latitude"].to_numpy()[vi], r["longitude"].to_numpy()[vi]
        )
    )
    assert naive["tau_mle_km"] > 1.2 * 3.0  # the ring of restaurants grows with distance
    inv = fit_distance_decay(
        home[:, 0],
        home[:, 1],
        vi,
        users=inter["user_id"].to_numpy(),
        order=inter["first_ts"].to_numpy(),
        kind="inverse",
        **kw,
    )
    assert pl["mean_log_lik"] > inv["mean_log_lik"]  # the true shape fits best


def test_choice_model_use_mask():
    inter, r, home = _distance_only_world(2.0, seed=1)
    vi = r.index.get_indexer(inter["business_id"])
    use = np.zeros(len(vi), dtype=bool)
    use[:200] = True
    out = fit_distance_decay(
        home[:, 0],
        home[:, 1],
        vi,
        r["latitude"].to_numpy(),
        r["longitude"].to_numpy(),
        users=inter["user_id"].to_numpy(),
        order=inter["first_ts"].to_numpy(),
        use=use,
    )
    assert out["n"] == 200
    with pytest.raises(ValueError):
        fit_distance_decay(
            home[:, 0],
            home[:, 1],
            vi,
            r["latitude"].to_numpy(),
            r["longitude"].to_numpy(),
            use=np.zeros(len(vi), bool),
        )


def test_price_recency_rating_and_cuisine_features():
    np.testing.assert_allclose(
        price_compatibility(np.array([1.0, 2.0, 4.0, NAN]), [2, 3]), [2 / 3, 1.0, 2 / 3, NAN]
    )
    assert np.isnan(price_compatibility(np.array([2.0]), [])).all()
    np.testing.assert_allclose(
        recency_weights(np.array([0.0, 30.0, 60.0, -5.0]), 30.0), [1, 0.5, 0.25, 1]
    )
    r = rating_score(np.array([5.0, 5.0, NAN]), np.array([1000, 1, 0]), m=10, prior=3.0)
    assert r[0] > r[1] > (3.0 - 1) / 4 - 1e-9 and np.isnan(r[2])  # few reviews: shrunk to prior
    tags = [{"pizza"}, {"sushi"}, {"pizza", "italian"}, set()]
    aff = cuisine_affinity(
        tags, np.array([0, 2]), np.array([1.0, 3.0]), ["sushi"], onboarding_weight=2.0
    )
    # denominator 1 + 3 + 2 = 6: pizza 4/6, italian 3/6, sushi 2/6
    assert aff == pytest.approx({"pizza": 4 / 6, "italian": 0.5, "sushi": 1 / 3})
    np.testing.assert_allclose(cuisine_scores(tags, aff), [4 / 6, 1 / 3, 4 / 6, 0.0])
    assert np.isnan(cuisine_scores(tags, {})).all()


def test_pairwise_similarity_catches_chains_and_neighbours():
    tags = [{"pizza"}, {"pizza"}, {"sushi"}, {"thai"}]
    names = ["Joe's Pizza", "joes  pizza", "Sushi A", "Thai B"]
    lat = np.array([40.0, 40.0, 40.0, 41.0])
    lon = np.array([-75.0, -75.0, -75.0, -75.0])
    s = pairwise_similarity(np.arange(4), tags=tags, lat=lat, lon=lon, names=names)
    assert np.allclose(np.diag(s), 1) and np.allclose(s, s.T)
    assert s[0, 1] == 1.0  # same normalised name: two branches of a chain
    assert s[0, 2] > s[0, 3]  # same block beats 111 km away, both with other cuisines
    assert pairwise_similarity(np.arange(2)).shape == (2, 2)


def test_mmr_formula_and_extremes():
    rel = np.array([1.0, 0.95, 0.5, 0.0])
    sim = np.array([[1, 0.99, 0, 0], [0.99, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    assert mmr_select(rel, sim, 4, lam=1.0).tolist() == [0, 1, 2, 3]  # pure relevance
    # lambda = 0.5, after item 0: item 1 scores 0.5 * 0.95 - 0.5 * 0.99 = -0.02, item 2
    # 0.25, item 3 0. Then item 3 (0) still beats the near-duplicate item 1 (-0.02).
    assert mmr_select(rel, sim, 4, lam=0.5).tolist() == [0, 2, 3, 1]
    assert mmr_select(rel, sim, 2, lam=0.0).tolist()[1] in (2, 3)
    with pytest.raises(ValueError):
        mmr_select(rel, sim, 2, lam=1.5)
    with pytest.raises(ValueError):
        mmr_select(rel, sim[:2, :2], 2, lam=0.5)


# ------------------------------------------------------------------ candidates


class _Vec(Scorer):
    def __init__(self, name, v, nominates=True):
        self.name, self.v, self.nominates = name, v, nominates

    def scores(self, ctx):
        return self.v


def test_user_context_validation():
    with pytest.raises(ValueError):
        UserContext(history_items=[1, 2], history_weights=[1.0])
    with pytest.raises(ValueError):
        UserContext(history_items=[1], history_weights=[-1.0])
    assert UserContext(history_items=[3, 4]).n_interactions == 2


def test_generate_respects_eligibility_missing_and_ties():
    v = np.array([0.5, NAN, 0.9, 0.5, 0.7])
    eligible = np.array([True, True, True, True, False])
    c = generate(_Vec("a", v), UserContext(), 3, eligible)
    assert c.items.tolist() == [2, 0, 3]  # 4 ineligible, 1 unscorable, tie 0/3 by index
    assert generate(_Vec("a", None), UserContext(), 3, eligible).items.size == 0


def test_merge_deduplicates_and_keeps_source_scores():
    a = Candidates("a", np.array([5, 1]), np.array([0.9, 0.8]))
    b = Candidates("b", np.array([1, 7]), np.array([3.0, 2.0]))
    pool = merge_candidates([a, b])
    assert pool.items.tolist() == [1, 5, 7]
    np.testing.assert_array_equal(pool.nominated, [[True, True], [True, False], [False, True]])
    np.testing.assert_allclose(pool.source_scores, [[0.8, 3.0], [0.9, NAN], [NAN, 2.0]])
    with pytest.raises(ValueError):
        merge_candidates([a, a])
    with pytest.raises(ValueError):
        merge_candidates([Candidates("c", np.array([1, 1]), np.array([1.0, 1.0]))])


def test_collaborative_and_mf_sources_match_their_models(engine):
    b = engine.bundle
    u = uid(engine, 3)
    items, values = b.als.train_[u].indices, b.als.train_[u].data
    ctx = UserContext(user_idx=u, history_items=items, history_weights=np.ones(items.size))
    cf = CollaborativeSource(b.knn).scores(ctx)
    known = np.diff(b.knn.train_.tocsc().indptr) > 0
    np.testing.assert_allclose(cf[known], b.knn.score(np.array([u]))[0][known])
    assert np.isnan(cf[~known]).all()  # b20 has no interactions: CF cannot score it
    mf = MatrixFactorizationSource(b.als)
    np.testing.assert_allclose(mf.scores(ctx)[known], b.als.score(np.array([u]))[0][known])
    app = UserContext(history_items=items, history_weights=values)  # same history, no row
    np.testing.assert_allclose(mf.user_vector(app), b.als.fold_in(items, values))
    assert (
        mf.scores(UserContext()) is None
        and CollaborativeSource(b.knn).scores(UserContext()) is None
    )


def test_geo_source_and_feature_availability(engine, num):
    lat, lon = engine._lat, engine._lon
    geo = GeoSource(lat, lon, tau_km=2.0)
    assert geo.scores(UserContext()) is None
    near = geo.scores(UserContext(location=(39.95, -75.16), radius_km=50))
    assert num[np.nanargmax(near)] < 10
    assert np.isnan(near[num >= 10]).all()  # Tampa is outside 50 km
    assert PriceFeature(engine._price).scores(UserContext()) is None
    assert TimeFeature(None).scores(UserContext(hour=8)) is None
    with pytest.raises(ValueError):
        GeoSource(lat, lon, tau_km=0)


# ------------------------------------------------------------------ blending


def test_simplex_and_config_validation():
    assert simplex({"a": 2, "b": 6}) == {"a": 0.25, "b": 0.75}
    for bad in ({"a": -1, "b": 2}, {"a": 0}, {"a": NAN}):
        with pytest.raises(ValueError):
            simplex(bad)
    assert sum(HybridConfig().weights.values()) == pytest.approx(1.0)
    for bad in (
        {"missing": "median"},
        {"mmr_lambda": 2},
        {"candidates_per_source": 0},
        {"max_distance_km": 0},
    ):
        with pytest.raises(ValueError):
            HybridConfig(**bad)


def test_credibility_moves_collaborative_weight_to_content_and_popularity():
    names = ["content", "cf", "mf", "popularity", "geo"]
    base = np.array([0.2, 0.2, 0.3, 0.1, 0.2])
    w = effective_weights(base, names, np.array([0, 5, 10_000]), k0=5.0)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    np.testing.assert_allclose(w[0], [0.2 + 0.5 * 2 / 3, 0, 0, 0.1 + 0.5 / 3, 0.2])  # n = 0
    np.testing.assert_allclose(w[1, 1:3], base[1:3] / 2)  # n = k0: half weight
    np.testing.assert_allclose(w[2], base, atol=1e-3)  # lots of history: as configured
    assert credibility(5, 0.0) == 1.0
    # content and popularity at 0: the lost weight goes to the other components (geo)
    w = effective_weights(np.array([0, 0, 0.5, 0, 0.5]), names, np.array([0]), 5.0)
    np.testing.assert_allclose(w[0], [0, 0, 0, 0, 1])
    # only MF configured: nothing to fall back to, so no shrinkage
    w = effective_weights(np.array([0, 0, 1.0, 0, 0]), names, np.array([0]), 5.0)
    np.testing.assert_allclose(w[0], [0, 0, 1, 0, 0])


def test_blend_formula_availability_and_policies():
    x = np.array([[1.0, 0.0, NAN], [0.5, NAN, NAN], [0.0, 1.0, NAN]])
    w = np.array([0.5, 0.25, 0.25])
    s, used = blend(x, w, "zero")
    np.testing.assert_allclose(used, [2 / 3, 1 / 3, 0])  # column 3 unavailable: dropped
    np.testing.assert_allclose(s, [2 / 3, 1 / 3, 1 / 3])
    s, _ = blend(x, w, "renormalize")
    np.testing.assert_allclose(s, [2 / 3, 0.5, 1 / 3])  # row 2 judged on what is known
    assert blend(np.full((2, 1), NAN), np.array([1.0]))[0].tolist() == [0, 0]
    with pytest.raises(ValueError):
        blend(x, w, "median")  # type: ignore[arg-type]
    raw = np.array([[3.0, NAN], [NAN, NAN]])
    np.testing.assert_allclose(fill_typical(raw, np.array([7.0, 9.0])), [[3.0, NAN], [7.0, NAN]])


def test_typical_fill_does_not_inherit_the_pools_top_score(hybrid, num):
    """A restaurant MF cannot score gets an AVERAGE MF score, not the pool's median."""
    ctx = UserContext(cuisines=["Pizza"], history_items=np.array([0]))
    pool, raw = hybrid.pool(ctx)
    mf = hybrid.names_.index("mf")
    b20 = np.flatnonzero(num == 20)[0]  # no interactions
    new = int(np.flatnonzero(pool.items == b20)[0])
    assert np.isnan(raw[new, mf])
    filled = hybrid.prepare(raw, pool)
    assert filled[new, mf] == pytest.approx(pool.typical[mf])
    assert filled[new, mf] <= np.nanmax(raw[:, mf])


# ------------------------------------------------------------------ the engine


def test_known_user_list_is_valid_and_explained(engine, hybrid, num):
    u = uid(engine, 2)  # a pizza-cluster user
    b = engine.bundle
    items, values = b.als.train_[u].indices, b.als.train_[u].data
    seen = b.train[u].indices
    res = hybrid.recommend(
        UserContext(user_idx=u, history_items=items, history_weights=values, exclude_items=seen), 5
    )
    assert res.strategy == "personalized" and res.items.size == 5
    assert not set(res.items) & set(seen) and len(set(res.items)) == 5
    assert (np.diff(res.scores) <= 1e-12).all()
    assert (num[res.items] < 10).mean() >= 0.6
    assert sum(res.weights.values()) == pytest.approx(1.0) and "geo" not in res.weights
    assert list(res.components.columns) == hybrid.names_
    assert all(res.nominated_by) and res.pool_size >= 5


def test_new_user_strategies_and_new_restaurant_reach(hybrid, num):
    onboarding = hybrid.recommend(UserContext(cuisines=["Sushi Bars"]), 5)
    assert onboarding.strategy == "new_user_onboarding"
    assert (num[onboarding.items] >= 10).all()  # sushi places only
    assert "mf" not in onboarding.weights and "cf" not in onboarding.weights
    # b20 has no interactions at all, but its metadata (sushi) is known: content reaches it.
    b20 = int(np.flatnonzero(num == 20)[0])
    assert b20 in hybrid.recommend(UserContext(cuisines=["Sushi Bars"]), 11).items
    cold = hybrid.recommend(UserContext(), 3)
    assert cold.strategy == "new_user_popularity" and set(cold.weights) <= {"popularity", "rating"}
    sparse = hybrid.recommend(UserContext(history_items=np.array([0])), 3)
    assert sparse.strategy == "sparse_user"


def test_eligibility_location_and_mmr(hybrid, num):
    eligible = np.ones(21, dtype=bool)
    eligible[:5] = False
    res = hybrid.recommend(UserContext(cuisines=["Pizza"]), 5, eligible=eligible)
    assert (res.items >= 5).all()
    near_tampa = hybrid.recommend(UserContext(location=(27.96, -82.45)), 5)
    assert (num[near_tampa.items] >= 10).all()  # Philadelphia is beyond max_distance_km
    plain = hybrid.recommend(UserContext(location=(27.96, -82.45)), 8)
    diverse = hybrid.recommend(UserContext(location=(27.96, -82.45)), 8, mmr_lambda=0.3)
    assert set(plain.items) != set(diverse.items) or plain.items.tolist() != diverse.items.tolist()
    few = hybrid.recommend(UserContext(), 50)
    assert few.items.size == 21  # fewer candidates than k: return what exists
    far = HybridRecommender(
        hybrid.scorers,
        replace(hybrid.config, max_distance_km=None),
        n_items=21,
        lat=hybrid.sim_kw["lat"],
        lon=hybrid.sim_kw["lon"],
    )
    assert far.recommend(UserContext(location=(27.96, -82.45)), 21).items.size == 21
    with pytest.raises(ValueError):
        hybrid.recommend(UserContext(), 0)


def test_percentile_needs_references_for_unbounded_scores(hybrid):
    cfg = replace(hybrid.config, normalization="percentile")
    with pytest.raises(ValueError):
        HybridRecommender(hybrid.scorers, cfg, n_items=21)
    refs = {
        n: PercentileNormalizer().fit(np.linspace(-1, 1, 50))
        for n in ("content", "cf", "mf", "popularity")
    }
    h = HybridRecommender(hybrid.scorers, cfg, n_items=21, references=refs)
    assert h.recommend(UserContext(cuisines=["Pizza"]), 3).items.size == 3


# ------------------------------------------------------------------ tuning


def test_simplex_grid_covers_the_simplex():
    g = simplex_grid(5, 0.1)
    assert g.shape == (1001, 5)  # C(14, 4)
    np.testing.assert_allclose(g.sum(axis=1), 1.0)
    assert (g >= 0).all() and len({tuple(r) for r in g.round(6)}) == 1001
    with pytest.raises(ValueError):
        simplex_grid(3, 0.3)


def _ndcg(items, relevant, n_rel, k):
    gains = np.isin(items[:k], relevant).astype(float)
    disc = 1 / np.log2(np.arange(2, k + 2))
    return float(gains @ disc[: gains.size] / disc[: min(n_rel, k)].sum())


@pytest.mark.parametrize("missing", ["typical", "zero", "renormalize"])
def test_batched_evaluator_ranks_exactly_like_the_engine(hybrid, engine, missing):
    """Weights tuned offline mean the same thing when served."""
    h = HybridRecommender(hybrid.scorers, replace(hybrid.config, missing=missing), n_items=21)
    b = engine.bundle
    contexts, relevant = [], []
    rng = np.random.default_rng(0)
    for u in range(20):
        items, values = b.als.train_[u].indices, b.als.train_[u].data
        ctx = UserContext(
            user_idx=u if u % 2 else None, history_items=items[:3], history_weights=values[:3]
        )
        contexts.append(ctx)
        relevant.append(rng.choice(21, 4, replace=False))
    data = tuning_data(h, contexts, relevant)
    for w in (h.config.weights, {"content": 1.0}, {"mf": 0.5, "popularity": 0.5}):
        cfg = replace(h.config, weights={n: w.get(n, 0.0) + 1e-12 * (n not in w) for n in h.names_})
        hh = HybridRecommender(hybrid.scorers, cfg, n_items=21)
        manual = []
        for ctx, rel in zip(contexts, relevant, strict=True):
            items = hh.recommend(ctx, 5).items
            manual.append(_ndcg(items, rel, len(rel), 5))
        assert evaluate_weights(data, cfg.weights, k=5, missing=missing) == pytest.approx(
            np.mean(manual), abs=1e-9
        )


def test_tuning_finds_the_informative_component(hybrid, engine, num):
    b = engine.bundle
    rows = [uid(engine, n) for n in range(20)]
    contexts = [
        UserContext(
            user_idx=u, history_items=b.als.train_[u].indices, exclude_items=b.train[u].indices
        )
        for u in rows
    ]
    # Targets = each user's own cluster, unseen items: CF/MF know this, popularity does not.
    clusters = [np.flatnonzero(num < 10), np.flatnonzero((num >= 10) & (num < 20))]
    relevant = [np.setdiff1d(clusters[n >= 10], b.train[u].indices) for n, u in enumerate(rows)]
    data = tuning_data(hybrid, contexts, relevant)
    best, table = tune_weights(data, tune=["mf", "popularity"], k=5, step=0.25)
    assert best["mf"] > best["popularity"] and len(table) == 5
    coord, _ = tune_weights(data, k=5, method="coordinate", step=0.5, start={"popularity": 1.0})
    assert evaluate_weights(data, coord, k=5) >= evaluate_weights(data, {"popularity": 1.0}, k=5)
    assert 0.0 < data.candidate_recall <= 1.0
    with pytest.raises(ValueError):
        tune_weights(data, tune=["mf"], fixed={n: 1.0 for n in data.names if n != "mf"})


# ------------------------------------------------------------------ service and study


def test_v1_context_drives_geography_radius_and_diversity(engine):
    with TestClient(create_app(engine=engine)) as client:

        def call(**ctx):
            body = {
                "user_id": "app-user",
                "k": 5,
                "profile": {"cuisines": [], "price_levels": [], "dietary": [], "interactions": []},
                "exclude_business_ids": [],
            }
            if ctx:
                body["context"] = ctx
            return client.post("/v1/recommendations", json=body)

        tampa = [i["business_id"] for i in call(latitude=27.96, longitude=-82.45).json()["items"]]
        assert all(int(b[1:]) >= 10 for b in tampa)
        r = call(latitude=39.95, longitude=-75.16, radius_km=5, hour=20, diversity=0.5)
        ids = [i["business_id"] for i in r.json()["items"]]
        assert (
            r.status_code == 200 and ids and all(int(b[1:]) < 10 for b in ids) and CLOSED not in ids
        )
        assert call().status_code == 200  # context is optional (older backends)
        for bad in (
            {"latitude": 95, "longitude": 0},
            {"latitude": 1, "longitude": 1, "hour": 24},
            {"latitude": 1, "longitude": 1, "diversity": 2},
            {"latitude": 1},  # half a location
            {"radius_km": 5},  # a radius around nothing
        ):
            assert call(**bad).status_code == 422
        # no location: hour and diversity still apply
        assert call(hour=8, diversity=0.3).status_code == 200


def test_bundle_without_cf_source_still_serves():
    inter, rest = synthetic_data()
    bundle = build_bundle(inter, rest, als_factors=4, semantic_dim=None)
    assert bundle.knn is not None and bundle.hybrid["missing"] == "typical"
    bundle.knn = None  # a bundle saved before the hybrid engine existed
    eng = RecommendationEngine(bundle)
    assert "cf" not in eng.hybrid.scorers
    strategy, items = eng.recommend("u0", RecommendationFilters(k=3))
    assert strategy == "personalized" and len(items) == 3


def test_hybrid_study_end_to_end(tmp_path):
    inter, rest, onb = synthetic_geo_world(n_users=240, n_items=150, visits_per_user=12, seed=2)
    res = run_study(inter, rest, onb, factors=8, candidates_per_source=40, grid_step=0.5)
    assert {"only_mf", "only_geo", "hybrid_default", "hybrid_tuned"} <= set(res["ranking"].index)
    assert set(res["selection"]["normalization"]) == {"minmax", "rank", "percentile"}
    assert set(res["selection"]["missing"]) == {"typical", "zero", "renormalize"}
    assert res["distance_fit"]["exponential"]["tau_km"] > 0
    assert res["decay_chosen"]["kind"] in ("exponential", "gaussian", "inverse")
    assert res["mmr"]["lambda"].tolist() == [1.0, 0.9, 0.7, 0.5, 0.3]
    segments = set(res["cold_start"]["segment"])
    assert "new_user" in segments and {"sparse_user_n=1", "sparse_user_n=4"} <= segments
    assert res["new_restaurants"]["only_mf"]["new_restaurant_slots"] == 0
    write_report(res, tmp_path, "synthetic (generated; not Yelp)", 10)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "synthetic (generated; not Yelp)" in text and "Cold start" in text
    assert pd.read_csv(tmp_path / "selection.csv").shape[0] == 9
