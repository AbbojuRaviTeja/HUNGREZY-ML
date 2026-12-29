"""Evaluation framework and learning to rank: metrics, splits, leakage guards, LambdaRank,
MLflow tracking and the end-to-end ranking study."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hungrezy_ml.evaluation import metrics as M
from hungrezy_ml.evaluation.hybrid_study import synthetic_geo_world
from hungrezy_ml.evaluation.mlflow_tracking import MlflowTracker
from hungrezy_ml.evaluation.ranking_study import (
    grades,
    rank_frame,
    run_ranking_study,
    write_report,
)
from hungrezy_ml.evaluation.splits import future_leakage, per_user_temporal_split, temporal_split
from hungrezy_ml.recsys.candidates import CandidatePool, UserContext
from hungrezy_ml.recsys.ltr import LambdaRankRanker, LeakageError
from hungrezy_ml.recsys.ranking_features import (
    EXTRA_FEATURES,
    FeatureStore,
    candidate_features,
    check_label_window,
    feature_columns,
)

NAN = np.nan


def rel(rows, n=10):
    m = sp.lil_matrix((len(rows), n))
    for r, d in enumerate(rows):
        for i, g in d.items():
            m[r, i] = g
    return m.tocsr()


# ------------------------------------------------------------------ metrics


def test_graded_dcg_matches_the_formula_by_hand():
    recs = np.array([[0, 1, 2]])
    relevant = rel([{0: 2, 2: 1, 3: 2}])  # item 3 is relevant but not recommended
    dcg = (2**2 - 1) / np.log2(2) + 0 + (2**1 - 1) / np.log2(4)  # 3 + 0.5
    idcg = 3 / np.log2(2) + 3 / np.log2(3) + 1 / np.log2(4)  # grades sorted: 2, 2, 1
    m = M.ranking_metrics(recs, relevant, 3, gains="exponential")
    assert m["ndcg@3"] == pytest.approx(dcg / idcg)
    # precision / recall stay binary whatever the grades
    assert m["precision@3"] == pytest.approx(2 / 3) and m["recall@3"] == pytest.approx(2 / 3)


def test_binary_gains_ignore_stored_values():
    recs = np.array([[0, 1]])
    a = M.ranking_metrics(recs, rel([{1: 5.0}]), 2)  # e.g. star ratings in the matrix
    b = M.ranking_metrics(recs, rel([{1: 1.0}]), 2)
    assert a == b
    assert a["ndcg@2"] == pytest.approx(1 / np.log2(3))
    with pytest.raises(ValueError):
        M.ranking_metrics(recs, rel([{1: 1.0}]), 2, gains="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        M.ranking_metrics(recs, rel([{1: -1.0}]), 2, gains="exponential")


def test_map_and_hit_rate():
    recs = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    m = M.ranking_metrics(recs, rel([{1: 1, 3: 1}, {9: 1}]), 4)
    # user 0: AP = (1/2 + 2/4) / 2 = 0.5; user 1: no hit, AP 0
    assert m["map@4"] == pytest.approx(0.25)
    assert m["hit_rate@4"] == pytest.approx(0.5)


def test_coverage_gini_and_popularity_bias():
    recs = np.array([[0, 1, -1], [-1, -1, -1], [0, 2, 3]])
    assert M.user_coverage(recs) == pytest.approx(2 / 3)
    assert M.user_coverage(recs, min_items=3) == pytest.approx(1 / 3)
    assert M.gini(np.ones(5)) == pytest.approx(0.0)
    assert M.gini(np.array([0, 0, 0, 10.0])) == pytest.approx(0.75)  # (n - 1) / n
    pop = np.array([100.0, 10, 10, 10, 10, 10, 10, 10, 10, 10])
    b = M.popularity_bias(np.array([[0, 0], [0, 1]]), pop, head_share=0.1)
    assert b["arp"] == pytest.approx(77.5)
    assert b["arp_lift"] == pytest.approx(77.5 / 19.0)
    assert b["head_slots"] == pytest.approx(0.75)  # item 0 is the 10 % head
    assert np.isnan(M.popularity_bias(np.full((1, 2), -1), pop)["arp"])


def test_rmse_and_mae():
    assert M.rmse([3, 4], [4, 4]) == pytest.approx(np.sqrt(0.5))
    assert M.mae([3, 5], [4, 4]) == pytest.approx(1.0)
    assert np.isnan(M.rmse([], []))
    with pytest.raises(ValueError):
        M.rmse([1, 2], [1])
    with pytest.raises(ValueError):
        M.mae([1, NAN], [1, 2])


# ------------------------------------------------------------------ splits


def _timeline():
    rows = []
    for u, n in (("a", 5), ("b", 4), ("c", 2)):
        for j in range(n):
            ts = pd.Timestamp("2020-01-01") + pd.Timedelta(days=10 * j + (5 if u == "b" else 0))
            rows.append((u, f"i{j}", 4, ts))
    return pd.DataFrame(rows, columns=["user_id", "business_id", "rating", "first_ts"])


def test_per_user_split_holds_out_each_users_last_interactions():
    s = per_user_temporal_split(_timeline(), val_n=1, test_n=1, min_train=2)
    test = s.test.set_index("user_id")["business_id"].to_dict()
    assert test == {"a": "i4", "b": "i3"}  # c has 2 < 2 + 1 + 1 interactions: train only
    assert s.val.set_index("user_id")["business_id"].to_dict() == {"a": "i3", "b": "i2"}
    assert set(s.train[s.train["user_id"] == "c"]["business_id"]) == {"i0", "i1"}
    assert len(s.train) + len(s.val) + len(s.test) == 11
    with pytest.raises(ValueError):
        per_user_temporal_split(_timeline(), test_n=0)
    with pytest.raises(ValueError):
        per_user_temporal_split(_timeline(), val_n=1, test_n=1, min_train=10)


def test_per_user_split_leaks_the_future_and_the_global_split_does_not():
    inter, _, _ = synthetic_geo_world(n_users=120, n_items=80, visits_per_user=10, seed=3)
    per_user = per_user_temporal_split(inter, val_n=1, test_n=1)
    glob = temporal_split(inter)
    assert future_leakage(per_user)["share_after_test_start"] > 0.3
    assert future_leakage(glob) == {"share_after_test_start": 0.0, "share_after_median_test": 0.0}
    assert glob.train["first_ts"].max() < glob.val["first_ts"].min()


# ------------------------------------------------------------------ features and leakage


def _store():
    inter = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2"],
            "business_id": ["b0", "b1", "b0"],
            "rating": [5, 3, 4],
            "first_ts": pd.to_datetime(["2020-01-01", "2020-01-05", "2020-01-09"]),
        }
    )
    items = pd.Index(["b0", "b1", "b2"])
    lat, lon = np.array([40.0, 40.0, 41.0]), np.array([-75.0, -75.01, -75.0])
    return inter, items, lat, lon


def test_feature_store_uses_only_data_before_the_cutoff():
    inter, items, lat, lon = _store()
    st = FeatureStore.fit(inter, items, pd.Timestamp("2020-01-11"), lat, lon)
    np.testing.assert_allclose(st.stars, [4.5, 3.0, NAN])
    np.testing.assert_allclose(st.reviews, [2, 1, 0])
    np.testing.assert_allclose(st.days_since_last, [2.0, 6.0, NAN])
    with pytest.raises(LeakageError):
        FeatureStore.fit(inter, items, pd.Timestamp("2020-01-09"), lat, lon)
    check_label_window(st, pd.Timestamp("2020-01-11"))
    with pytest.raises(LeakageError):
        check_label_window(st, pd.Timestamp("2020-01-10"))


class _Hybrid:
    """Minimal stand-in: two components, min-max normalisation."""

    names_: ClassVar[list[str]] = ["content", "geo"]

    @staticmethod
    def normalise(raw):
        from hungrezy_ml.recsys.normalization import minmax

        return np.column_stack([minmax(raw[:, j]) for j in range(raw.shape[1])])


def test_candidate_features_rows_follow_the_pool():
    inter, items, lat, lon = _store()
    st = FeatureStore.fit(inter, items, pd.Timestamp("2020-01-11"), lat, lon)
    pool = CandidatePool(
        items=np.array([0, 2]),
        sources=["content", "geo"],
        nominated=np.array([[True, True], [False, True]]),
        source_scores=np.zeros((2, 2)),
    )
    raw = np.array([[0.2, NAN], [0.6, 0.9]])
    h = _Hybrid()
    ctx = UserContext(history_items=np.array([1]), location=(40.0, -75.0))
    f = candidate_features(h, ctx, pool, raw, st, user_days_since_last=3.0)
    assert f["item_idx"].tolist() == [0, 2]
    assert list(f.columns) == ["item_idx", *feature_columns(h)]
    assert f["content"].tolist() == [0.0, 1.0] and np.isnan(f["geo"][0])  # missing stays NaN
    assert f["content_raw"].tolist() == [0.2, 0.6]
    assert f["n_sources"].tolist() == [2.0, 1.0]
    assert f["distance_km"][0] == pytest.approx(0.0) and f["distance_km"][1] > 100
    assert f["user_log_activity"].tolist() == [np.log1p(1)] * 2
    assert f["user_days_since_last"].tolist() == [3.0, 3.0]
    nowhere = candidate_features(h, UserContext(), pool, raw, st)
    assert nowhere["distance_km"].isna().all() and nowhere["user_days_since_last"].isna().all()
    assert set(EXTRA_FEATURES) <= set(f.columns)


def test_grades_map_stars_to_relevance_levels():
    window = pd.DataFrame(
        {
            "user_id": ["u", "u", "u", "u", "v"],
            "business_id": ["b0", "b1", "b2", "b0", "zz"],
            "rating": [5, 4, 3, 4, 5],
        }
    )
    g = grades(window, pd.Index(["b0", "b1", "b2"]))
    assert g == {"u": {0: 2, 1: 1}}  # 3 stars is not relevant, unknown item dropped


# ------------------------------------------------------------------ LambdaRank


def _ltr_frame(seed=0, n_q=60, n_c=12):
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        x = rng.normal(size=n_c)
        noise = rng.normal(size=n_c)
        label = (x > 0.8).astype(int) + (x > 1.5).astype(int)  # graded by the signal
        for c in range(n_c):
            rows.append((q, c, x[c], noise[c], label[c]))
    return pd.DataFrame(rows, columns=["qid", "item_idx", "signal", "noise", "label"])


def test_lambdarank_groups_by_query_and_learns_the_signal():
    train, valid = _ltr_frame(0), _ltr_frame(1)
    r = LambdaRankRanker(n_estimators=300, min_child_samples=5, group_col="qid", eval_at=5).fit(
        train, ["signal", "noise"], eval_frame=valid, early_stopping_rounds=20
    )
    assert 1 <= r.best_iteration_ <= 300
    imp = r.feature_importance()
    assert imp.index[0] == "signal"
    recs = rank_frame(r, valid, 60, 3)
    # Labels are graded by thresholds, so items with the same label are tied: check that
    # the first item has the best label of its query.
    lab = valid.set_index(["qid", "item_idx"])["label"]
    first = np.array([lab[(q, int(recs[q, 0]))] for q in range(60)])
    best = valid.groupby("qid")["label"].max().to_numpy()
    assert (first == best).mean() > 0.9
    with pytest.raises(ValueError):
        LambdaRankRanker(group_col="qid").fit(train.sample(frac=1, random_state=0), ["signal"])


def test_rank_frame_leaves_queries_without_candidates_empty():
    frame = _ltr_frame(0, n_q=3)
    r = LambdaRankRanker(n_estimators=20, min_child_samples=5, group_col="qid").fit(
        frame, ["signal"]
    )
    recs = rank_frame(r, frame[frame["qid"] != 1], 3, 4)
    assert (recs[1] == -1).all() and (recs[[0, 2]] >= 0).all()
    assert len(set(recs[0])) == 4  # no duplicates within a list


# ------------------------------------------------------------------ MLflow


class FakeMlflow:
    def __init__(self):
        self.runs, self.experiments, self.uri = [], {}, None

    def set_tracking_uri(self, uri):
        self.uri = uri

    def get_experiment_by_name(self, name):
        return self.experiments.get(name)

    def create_experiment(self, name, artifact_location):
        self.experiments[name] = artifact_location

    def set_experiment(self, name):
        self.current = name

    @contextmanager
    def start_run(self, run_name):
        run = {"name": run_name, "params": {}, "metrics": {}, "tags": {}, "artifacts": []}
        self.runs.append(run)
        yield SimpleNamespace(info=SimpleNamespace(run_id=f"r{len(self.runs)}"))

    def set_tags(self, t):
        self.runs[-1]["tags"] |= t

    def log_params(self, p):
        self.runs[-1]["params"] |= p

    def log_metrics(self, m):
        self.runs[-1]["metrics"] |= m

    def log_artifact(self, path):
        from pathlib import Path

        self.runs[-1]["artifacts"].append(Path(path).name)


def test_mlflow_tracker_records_everything_the_spec_asks_for(tmp_path):
    fake = FakeMlflow()
    t = MlflowTracker(tmp_path, "exp", mlflow_module=fake)
    assert fake.uri.startswith("sqlite:///") and fake.uri.endswith("mlflow.db")
    assert "exp" in fake.experiments
    model_file = tmp_path / "model.txt"
    model_file.write_text("trees")
    run_id = t.log_run(
        "lambdarank",
        dataset_version="abc123",
        params={"num_leaves": 31, "nested": {"lr": 0.05}},
        metrics={"ndcg@10": 0.25, "missing": NAN, "flag": True, "name": "x"},
        config={"features": ["a", "b"]},
        artifacts=[model_file, tmp_path / "absent.txt"],
        tags={"selected": "true"},
    )
    run = fake.runs[0]
    assert run_id == "r1" and run["name"] == "lambdarank"
    assert run["params"] == {"dataset_version": "abc123", "num_leaves": "31", "nested.lr": "0.05"}
    assert run["metrics"] == {"ndcg_at_10": 0.25}  # NaN, bools and text are skipped
    assert run["tags"]["model_name"] == "lambdarank" and run["tags"]["selected"] == "true"
    assert {"dataset_version", "started_at", "git_commit"} <= set(run["tags"])
    assert run["artifacts"] == ["config.json", "model.txt"]
    MlflowTracker(tmp_path, "exp", mlflow_module=fake)  # existing experiment is reused
    assert len(fake.experiments) == 1


@pytest.mark.slow
def test_mlflow_tracker_against_real_mlflow(tmp_path):
    pytest.importorskip("mlflow")
    t = MlflowTracker(tmp_path, "real")
    t.log_run("m", dataset_version="v1", params={"a": 1}, metrics={"ndcg@10": 0.5})
    runs = t.runs()
    assert len(runs) == 1 and runs["metrics.ndcg_at_10"].iloc[0] == 0.5
    assert runs["tags.dataset_version"].iloc[0] == "v1"


# ------------------------------------------------------------------ the study


def test_ranking_study_end_to_end(tmp_path):
    inter, rest, onb = synthetic_geo_world(n_users=300, n_items=200, visits_per_user=15, seed=1)
    fake = FakeMlflow()
    res = run_ranking_study(
        inter,
        rest,
        onb,
        factors=8,
        candidates_per_source=40,
        grid_step=0.25,
        ranker_grid=[{"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05}],
        max_rounds=100,
        tracker=MlflowTracker(tmp_path / "ml", "t", mlflow_module=fake),
        dataset_version="synthetic-test",
        artifact_dir=tmp_path / "art",
    )
    names = {
        "only_popularity",
        "only_content",
        "only_cf",
        "only_mf",
        "hybrid_default",
        "hybrid_tuned",
        "lambdarank",
    }
    assert set(res["selection"].index) == names == set(res["test"].index)
    assert res["final_model"] == res["selection"].index[0]  # chosen on validation B
    u = res["users"]
    assert u["val_A"] > 0 and u["val_B"] > 0
    t = res["test"]
    for col in (
        "ndcg@10",
        "ndcg_graded@10",
        "map@10",
        "hit_rate@10",
        "catalog_coverage",
        "user_coverage",
        "diversity",
        "novelty",
        "pop_arp",
        "pop_exposure_gini",
    ):
        assert t[col].notna().all(), col
    assert ((t["ndcg@10"] >= 0) & (t["ndcg@10"] <= 1)).all()
    assert set(res["split_investigation"]["split"]) == {"global", "per_user_last_2"}
    assert {"global_mean", "baseline_biases", "biased_mf"} == set(res["rating_prediction"].index)
    assert set(res["feature_importance"].index) == set(res["features"])
    # one MLflow run per model, exactly one marked as the selection
    assert sorted(r["name"] for r in fake.runs) == sorted(names)
    assert sum(r["tags"]["selected"] == "true" for r in fake.runs) == 1
    ltr = next(r for r in fake.runs if r["name"] == "lambdarank")
    assert "lambdarank_model.txt" in ltr["artifacts"] and "val_ndcg_at_10" in ltr["metrics"]
    write_report(res, tmp_path / "rep", "synthetic (generated; not Yelp)", 10)
    text = (tmp_path / "rep" / "report.md").read_text(encoding="utf-8")
    assert "Final model" in text and "Rating prediction" in text
