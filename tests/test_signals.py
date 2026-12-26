import numpy as np
import pandas as pd
import pytest

from hungrezy_ml.data.filters import IdEncoder
from hungrezy_ml.recsys.popularity import checkin_features
from hungrezy_ml.recsys.signals import (
    SignalConfig,
    build_signal_matrices,
    collect_events,
    extend_encoder,
)

T = pd.Timestamp("2020-01-01")


def inter(rows):
    df = pd.DataFrame(rows, columns=["user_id", "business_id", "rating", "last_ts"])
    df["last_ts"] = pd.to_datetime(df["last_ts"])
    return df


def events(rows, ts_col="event_ts"):
    df = pd.DataFrame(rows, columns=["user_id", "business_id", "event_type", ts_col])
    df[ts_col] = pd.to_datetime(df[ts_col])
    return df


ENC = IdEncoder(user_ids=pd.Index(["u1", "u2"]), item_ids=pd.Index(["a", "b", "c"]))
NO_DECAY = SignalConfig(half_life_days=None)


def dense(m):
    return m.toarray()


def test_strength_is_log_of_weighted_sum():
    ev = collect_events(
        inter([("u1", "a", 5, "2019-06-01"), ("u1", "b", 3, "2019-06-01")]),
        events([("u1", "a", "tip", "2019-07-01")]),
        events([("u1", "a", "save", "2019-08-01"), ("u1", "c", "view", "2019-08-01")]),
    )
    s = build_signal_matrices(ev, ENC, cutoff=T, config=NO_DECAY)
    # a: rating 5 (1.0) + tip (0.3) + save (1.0); b: rating 3 is neutral; c: view (0.1)
    np.testing.assert_allclose(dense(s.strength)[0], [np.log1p(2.3), 0.0, np.log1p(0.1)])
    assert s.blocked.nnz == 0
    assert s.by_kind == {"rating_3": 1, "rating_5": 1, "save": 1, "tip": 1, "view": 1}


def test_recency_decay_halves_weight_per_half_life():
    ev = collect_events(inter([("u1", "a", 5, T - pd.Timedelta(days=100))]))
    s = build_signal_matrices(ev, ENC, cutoff=T, config=SignalConfig(half_life_days=100))
    assert dense(s.strength)[0, 0] == pytest.approx(np.log1p(0.5))


def test_events_at_or_after_cutoff_are_ignored():
    ev = collect_events(
        inter([("u1", "a", 5, T)]), events([("u1", "b", "save", T + pd.Timedelta(days=1))])
    )
    s = build_signal_matrices(ev, ENC, cutoff=T, config=NO_DECAY)
    assert s.strength.nnz == 0 and s.n_events_used == 0


def test_latest_action_wins_between_positive_and_negative():
    app = events(
        [
            ("u1", "a", "save", "2019-01-01"),
            ("u1", "a", "dismiss", "2019-02-01"),  # dismissed after saving: blocked
            ("u1", "b", "unsave", "2019-01-01"),
            ("u1", "b", "save", "2019-02-01"),  # saved again: positive
            ("u2", "c", "impression", "2019-01-01"),  # shown, not clicked: NOT negative
        ]
    )
    ev = collect_events(inter([("u2", "a", 1, "2019-01-01")]), None, app)
    s = build_signal_matrices(ev, ENC, cutoff=T, config=NO_DECAY)
    assert dense(s.blocked).tolist() == [[1, 0, 0], [1, 0, 0]]  # u1-a dismiss, u2-a 1 star
    st = dense(s.strength)
    assert st[0, 0] == 0 and st[0, 1] == pytest.approx(np.log1p(1.0))
    assert st[1, 2] == 0 and s.blocked[1, 2] == 0  # impression: neither signal nor block


def test_extend_encoder_adds_signal_only_users_not_items():
    ev = collect_events(
        inter([("u1", "a", 5, "2019-01-01")]),
        events(
            [
                ("tipper", "a", "tip", "2019-01-01"),
                ("late", "a", "tip", "2021-01-01"),  # after the cutoff: not added
                ("other", "zz", "tip", "2019-01-01"),  # unknown item: not added
            ]
        ),
    )
    enc = extend_encoder(ENC, ev, T)
    assert list(enc.user_ids) == ["u1", "u2", "tipper"]
    assert list(enc.item_ids) == ["a", "b", "c"]


def test_config_rejects_negative_weights_and_overlapping_ratings():
    with pytest.raises(ValueError):
        SignalConfig(event_weights={"view": -1.0})
    with pytest.raises(ValueError):
        SignalConfig(negative_rating_max=4)


# ---------------------------------------------------------------- check-ins


def test_checkin_popularity_and_hour_profile():
    ck = pd.DataFrame(
        {
            "business_id": ["a"] * 30 + ["b"] * 2 + ["zz"],
            "checkin_ts": pd.to_datetime(
                ["2019-06-01 08:00"] * 30 + ["2019-06-01 20:00"] * 2 + ["2019-06-01 08:00"]
            ),
        }
    )
    f = checkin_features(ck, pd.Index(["a", "b", "c"]), half_life_days=None, prior_strength=4)
    assert f.popularity.tolist() == [30.0, 2.0, 0.0] and f.n_checkins == 32
    np.testing.assert_allclose(f.hourly.sum(axis=1), 1.0)
    # c has no check-ins: falls back to the global pattern (30 of 32 at 08:00).
    assert f.hourly[2, 8] == pytest.approx(30 / 32)
    # b: 2 at 20:00, shrunk towards the global 08:00 peak by the prior of 4.
    assert f.hourly[1, 20] == pytest.approx((2 + 4 * 2 / 32) / 6)
    # With only 2 check-ins the prior (4 pseudo-check-ins, mostly at 08:00) still dominates,
    # so b's smoothed peak is 08:00 and 20:00 scores 0.375 / 0.625 of it. Shrinkage at work.
    assert f.hour_relevance(8)[:2] == pytest.approx([1.0, 1.0])
    assert f.hour_relevance(20)[1] == pytest.approx(0.375 / 0.625)
    with pytest.raises(ValueError):
        f.hour_relevance(24)


def test_checkin_cutoff_prevents_leakage():
    ck = pd.DataFrame(
        {"business_id": ["a", "a"], "checkin_ts": pd.to_datetime(["2019-01-01", "2021-01-01"])}
    )
    f = checkin_features(ck, pd.Index(["a"]), cutoff=T, half_life_days=None)
    assert f.popularity.tolist() == [1.0]
