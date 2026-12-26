import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.evaluation import metrics as M
from hungrezy_ml.evaluation.evaluate import compare_models, evaluate_model, grid_search
from hungrezy_ml.evaluation.run import run_experiment
from hungrezy_ml.evaluation.splits import filter_train, partition_by_coldness, temporal_split
from hungrezy_ml.evaluation.tracking import ExperimentTracker, file_fingerprint
from hungrezy_ml.recsys.base import positive_feedback
from hungrezy_ml.recsys.mf import ALSRecommender
from hungrezy_ml.recsys.popularity import PopularityRecommender
from recsys_helpers import clustered_matrix


def rel(rows: list[list[int]], n_items: int = 10) -> sp.csr_matrix:
    r = [i for i, row in enumerate(rows) for _ in row]
    c = [j for row in rows for j in row]
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), n_items))


# ---------------------------------------------------------------- metrics (hand-computed)


def test_metrics_single_user_by_hand():
    recs = np.array([[3, 1, 7, 5]])  # relevant: {1, 5, 9}; hits at ranks 2 and 4
    m = M.ranking_metrics(recs, rel([[1, 5, 9]]), k=4)
    assert m["precision@4"] == pytest.approx(2 / 4)
    assert m["recall@4"] == pytest.approx(2 / 3)
    assert m["hit_rate@4"] == 1.0
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg@4"] == pytest.approx(dcg / idcg)
    assert m["map@4"] == pytest.approx((1 / 2 + 2 / 4) / 3)


def test_perfect_and_empty_lists():
    m = M.ranking_metrics(np.array([[1, 2]]), rel([[1, 2]]), k=2)
    assert m["ndcg@2"] == pytest.approx(1.0) and m["map@2"] == pytest.approx(1.0)
    z = M.ranking_metrics(np.array([[-1, -1]]), rel([[1]]), k=2)
    assert z["ndcg@2"] == 0.0 and z["hit_rate@2"] == 0.0


def test_users_without_relevant_items_are_excluded():
    m = M.ranking_metrics(np.array([[1, 2], [1, 2]]), rel([[1], []]), k=2)
    assert m["n_eval_users"] == 1
    assert m["precision@2"] == pytest.approx(0.5)


def test_padding_never_counts_as_hit():
    assert M.hits_matrix(np.array([[-1]]), rel([[0]])).sum() == 0


def test_beyond_accuracy_metrics():
    recs = np.array([[0, 1], [0, 2]])
    assert M.catalog_coverage(recs, 10) == pytest.approx(0.3)
    pop = np.array([8, 1, 2] + [0] * 7)
    assert M.novelty(recs, pop, n_users=8) == pytest.approx(np.mean([0, 3, 0, 2]))
    tags = [{"pizza"}, {"pizza"}, {"thai"}]
    assert M.intra_list_diversity(recs, tags) == pytest.approx(0.5)  # (0 + 1) / 2


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    base = rng.random(500)
    better = base + 0.1
    assert M.paired_bootstrap(better, base)["significant"]
    same = M.paired_bootstrap(base + rng.normal(0, 1e-3, 500), base)
    assert same["ci_low"] < 0.01
    with pytest.raises(ValueError):
        M.paired_bootstrap(np.ones(3), np.ones(4))


# ---------------------------------------------------------------- splits


def _timed(n=100):
    return pd.DataFrame(
        {
            "user_id": [f"u{i % 10}" for i in range(n)],
            "business_id": [f"b{i % 7}" for i in range(n)],
            "first_ts": pd.date_range("2015-01-01", periods=n, freq="D"),
        }
    )


def test_temporal_split_is_chronological_and_complete():
    df = _timed()
    s = temporal_split(df, val_frac=0.1, test_frac=0.2)
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
    assert s.train["first_ts"].max() < s.val["first_ts"].min()
    assert s.val["first_ts"].max() < s.test["first_ts"].min()
    assert len(s.test) == pytest.approx(20, abs=1)


@pytest.mark.parametrize(("v", "t"), [(0, 0.1), (0.5, 0.5), (1.2, 0.1)])
def test_temporal_split_bad_fractions(v, t):
    with pytest.raises(ValueError):
        temporal_split(_timed(), val_frac=v, test_frac=t)


def test_temporal_split_too_coarse_and_empty():
    df = _timed().assign(first_ts=pd.Timestamp("2020-01-01"))
    with pytest.raises(ValueError, match="coarse"):
        temporal_split(df)
    with pytest.raises(ValueError):
        temporal_split(_timed().iloc[:0])


def test_partition_by_coldness():
    train = pd.DataFrame({"user_id": ["u1"], "business_id": ["b1"]})
    target = pd.DataFrame({"user_id": ["u1", "u2", "u1"], "business_id": ["b1", "b1", "b9"]})
    p = partition_by_coldness(target, train)
    assert (len(p.warm), len(p.cold_user), len(p.cold_item)) == (1, 1, 1)


def test_filter_train_noop_and_kcore():
    df = _timed()
    assert filter_train(df, min_user=1, min_item=1) is df
    assert len(filter_train(df, min_user=200, min_item=1)) == 0


# ---------------------------------------------------------------- evaluate / compare / tune


def _split_matrices():
    full = positive_feedback(clustered_matrix())
    rng = np.random.default_rng(0)
    coo = full.tocoo()
    held = rng.random(coo.nnz) < 0.3
    mk = lambda m: sp.csr_matrix((coo.data[m], (coo.row[m], coo.col[m])), shape=full.shape)  # noqa: E731
    return mk(~held), mk(held)


def test_evaluate_and_compare_models():
    train, test = _split_matrices()
    models = {
        "popularity": PopularityRecommender().fit(train),
        "als": ALSRecommender(factors=4, iterations=10).fit(train),
    }
    s, per_user = evaluate_model(models["als"], test, seen=train, ks=(3, 5))
    assert {"ndcg@3", "ndcg@5", "coverage"} <= set(s)
    assert len(per_user[5]["ndcg"]) == s["n_eval_users"]
    board = compare_models(models, test, seen=train, ks=(5,), baseline="popularity")
    assert board.index[0] == "als"  # personalised beats popularity on clustered data
    assert "ci_low" in board.columns


def test_grid_search_picks_from_validation():
    train, val = _split_matrices()
    best, table = grid_search(
        lambda factors: ALSRecommender(factors=factors, iterations=8),
        {"factors": [1, 4]},
        train,
        val,
        k=5,
    )
    assert len(table) == 2
    assert best["factors"] in (1, 4)
    assert table["ndcg@5"].is_monotonic_decreasing


# ---------------------------------------------------------------- tracking


def test_tracker_records_lineage(tmp_path):
    t = ExperimentTracker(tmp_path / "exp")
    f = tmp_path / "manifest.json"
    f.write_text("{}")
    fp = file_fingerprint([f])
    run = t.log_run("als", params={"factors": 4}, metrics={"ndcg@10": 0.1}, dataset_fingerprint=fp)
    rec = json.loads((tmp_path / "exp" / f"{run}.json").read_text())
    assert rec["dataset_fingerprint"] == fp and rec["params"]["factors"] == 4
    assert len(t.runs()) == 1
    f.write_text('{"changed": true}')
    assert file_fingerprint([f]) != fp


# ---------------------------------------------------------------- end-to-end experiment


def test_run_experiment_end_to_end(tmp_path):
    full = clustered_matrix()
    coo = full.tocoo()
    rng = np.random.default_rng(1)
    inter = pd.DataFrame(
        {
            "user_id": [f"u{u}" for u in coo.row],
            "business_id": [f"b{i}" for i in coo.col],
            "rating": coo.data.astype("int8"),
            "first_ts": pd.Timestamp("2018-01-01")
            + pd.to_timedelta(rng.permutation(coo.nnz), unit="D"),
        }
    )
    inter["last_ts"] = inter["first_ts"]
    inter["n_reviews"] = np.int32(1)
    restaurants = pd.DataFrame(
        {
            "business_id": [f"b{i}" for i in range(20)],
            "cuisines": [["Pizza"] if i < 10 else ["Sushi"] for i in range(20)],
            "price_range": [1.0] * 20,
        }
    )
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    paths.ensure()
    inter.to_parquet(paths.data_processed / "interactions.parquet")
    restaurants.to_parquet(paths.data_processed / "restaurants.parquet")
    models = [
        ("popularity", PopularityRecommender(), True),
        ("als", ALSRecommender(factors=4, iterations=5), True),
    ]
    board = run_experiment(paths, k=5, min_user=1, min_item=1, models=models)
    assert set(board.index) == {"popularity", "als"}
    assert (paths.reports / "model_comparison.csv").is_file()
    assert len(list((paths.reports / "experiments").glob("*.json"))) == 2
