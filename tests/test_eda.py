import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.eda import stats
from hungrezy_ml.eda.report import run_report


@pytest.fixture
def inter():
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u3"],
            "business_id": ["a", "b", "c", "a", "b", "a"],
            "rating": [5, 4, 3, 5, 2, 1],
            "first_ts": pd.to_datetime(
                ["2018-01-01", "2018-06-01", "2019-01-01", "2019-02-01", "2020-01-01", "2020-05-01"]
            ),
        }
    )


@pytest.fixture
def restaurants():
    return pd.DataFrame(
        {
            "business_id": ["a", "b", "c"],
            "name": ["A", "B", "C"],
            "city": ["Philadelphia", "Philadelphia", "Tampa"],
            "state": ["PA", "PA", "FL"],
            "stars": [4.5, 3.0, 4.0],
            "latitude": [39.9, 39.95, 27.9],
            "longitude": [-75.1, -75.2, -82.4],
            "cuisines": [["Pizza", "Italian"], ["Pizza"], []],
        }
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [([1, 1, 1, 1], 0.0), ([0, 0, 0, 10], 0.75), ([], 0.0), ([0, 0], 0.0)],
)
def test_gini_known_values(values, expected):
    assert stats.gini(np.array(values)) == pytest.approx(expected)


def test_gini_rejects_negative():
    with pytest.raises(ValueError):
        stats.gini(np.array([-1, 2]))


def test_sparsity(inter):
    s = stats.sparsity(inter)
    assert (s["n_users"], s["n_items"], s["n_interactions"]) == (3, 3, 6)
    assert s["density"] == pytest.approx(6 / 9)
    assert s["sparsity"] == pytest.approx(1 - 6 / 9)


def test_rating_distribution_includes_all_stars(inter):
    rd = stats.rating_distribution(inter.iloc[:2])
    assert list(rd.index) == [1, 2, 3, 4, 5]
    assert rd.loc[1, "count"] == 0
    assert rd["share"].sum() == pytest.approx(1.0)


def test_long_tail(inter):
    lt = stats.long_tail(inter, head_share=0.34)  # top 2 of 3 items
    assert lt["interaction_share_of_head"] == pytest.approx(5 / 6)
    assert lt["items_with_1_interaction"] == 1


def test_top_cuisines(restaurants):
    tc = stats.top_cuisines(restaurants)
    assert tc.iloc[0].to_dict() == {"cuisine": "Pizza", "restaurants": 2}


def test_most_active_and_most_reviewed(inter, restaurants):
    assert stats.most_active_users(inter, 1).iloc[0]["user_id"] == "u1"
    top = stats.most_reviewed_restaurants(inter, restaurants, 1).iloc[0]
    assert (top["business_id"], top["interactions"], top["name"]) == ("a", 3, "A")


def test_user_rating_patterns_threshold(inter):
    assert stats.user_rating_patterns(inter, min_ratings=3).index.tolist() == ["u1"]


def test_geography_and_years(inter, restaurants):
    geo = stats.geographic_distribution(restaurants)
    assert geo["by_state"].iloc[0].to_dict() == {"state": "PA", "n": 2}
    assert stats.interactions_per_year(inter).to_dict() == {2018: 2, 2019: 2, 2020: 2}


def test_activity_summary_shape(inter):
    a = stats.activity_summary(inter)
    assert a.loc["max", "per_user"] == 3
    assert a.loc["max", "per_item"] == 3


def test_report_writes_figures_and_summary(tmp_path, inter, restaurants):
    paths = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    paths.ensure()
    restaurants.to_parquet(paths.data_processed / "restaurants.parquet")
    inter.to_parquet(paths.data_processed / "interactions.parquet")
    summary = run_report(paths)
    assert len(summary["figures"]) == 7
    for f in summary["figures"]:
        assert Path(f).is_relative_to(paths.figures)
        assert Path(f).stat().st_size > 0
    saved = json.loads((paths.reports / "eda_summary.json").read_text())
    assert saved["sparsity"]["n_interactions"] == 6
