"""Embedding export and the matrix factorisation comparison study."""

import numpy as np
import pandas as pd
import pytest

from hungrezy_ml.evaluation.cf_study import synthetic_world
from hungrezy_ml.evaluation.mf_study import run_study, write_report
from hungrezy_ml.recsys.base import positive_feedback
from hungrezy_ml.recsys.embeddings import (
    embedding_frame,
    export_embeddings,
    load_embeddings,
    neighbour_tag_agreement,
)
from hungrezy_ml.recsys.mf import ALSRecommender
from recsys_helpers import clustered_matrix

# ------------------------------------------------------------------ embeddings


def test_embeddings_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    pu, qi = rng.normal(size=(3, 4)), rng.normal(size=(2, 4))
    paths = export_embeddings(["u1", "u2", "u3"], ["b1", "b2"], pu, qi, tmp_path, prefix="als")
    ids, mat = load_embeddings(paths["users"])
    assert list(ids) == ["u1", "u2", "u3"] and ids.name == "user_id"
    np.testing.assert_allclose(mat, pu.astype(np.float32))
    ids, mat = load_embeddings(paths["restaurants"])
    assert list(ids) == ["b1", "b2"] and mat.shape == (2, 4)
    with pytest.raises(ValueError):
        embedding_frame(["a"], pu, "user_id")


def test_neighbour_tag_agreement_detects_structure():
    m = ALSRecommender(factors=4, iterations=10).fit(positive_feedback(clustered_matrix()))
    tags = [{"pizza"} if i < 10 else {"sushi"} for i in range(20)]
    res = neighbour_tag_agreement(m.item_factors_, tags, k=5)
    assert res["neighbours"] > 0.8 and res["lift"] > 1.5  # chance is 9/19 = 0.47
    noise = np.random.default_rng(0).normal(size=(20, 4))
    assert neighbour_tag_agreement(noise, tags, k=5)["lift"] < res["lift"]
    assert np.isnan(neighbour_tag_agreement(noise, [set()] * 20)["lift"])


# ------------------------------------------------------------------ study


def test_mf_study_end_to_end(tmp_path):
    inter, rest = synthetic_world(n_users=160, n_items=70, visits_per_user=15, seed=1)
    res = run_study(
        inter,
        rest,
        factors=8,
        svd_ranks=(2, 5),
        mf_regs=(0.5, 5.0),
        mf_epochs=15,
        als_iterations=3,
        bpr_epochs=5,
    )
    acc = res["rating_accuracy"]
    explicit = {"global_mean", "baseline_mu_bu_bi", "mf_plain", "mf_biased", "svd_hard_impute"}
    implicit = {"popularity", "pure_svd", "als_scratch", "als_implicit_lib", "bpr_scratch"}
    assert explicit <= set(acc.index) and not implicit & set(acc.index)
    assert implicit <= set(res["ranking"].index) and not explicit & set(res["ranking"].index)
    assert np.isfinite(acc["rmse"]).all() and (acc["rmse"] > 0).all()
    assert res["svd_rank_chosen"] in (2, 5)
    assert set(res["mf_selection"]["reg"]) >= {0.5, 5.0}
    write_report(res, tmp_path, "synthetic (generated; not Yelp)", 10)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "synthetic (generated; not Yelp)" in text and "explicit" in text.lower()
    for f in ("curves.png", "curves.csv", "rating_accuracy.csv", "ranking.csv"):
        assert (tmp_path / f).exists()
    curves = pd.read_csv(tmp_path / "curves.csv")
    assert {"mf_plain", "als_scratch", "bpr_scratch"} <= set(curves["model"])
    ids, mat = load_embeddings(
        tmp_path / "embeddings" / "als_scratch_restaurant_embeddings.parquet"
    )
    assert len(ids) == res["n_items"] and mat.shape[1] == 8
