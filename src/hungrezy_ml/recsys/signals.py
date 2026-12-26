"""Combine every feedback source into one implicit-feedback matrix for ALS.

Sources (each kept as observed by the data layer):
  interactions     explicit star ratings (latest per user and restaurant)
  implicit_events  Yelp tips: engagement without polarity
  app_events       HUNGREZY users: impression, view, click, save, unsave, dismiss

The math
--------
Implicit ALS (Hu, Koren & Volinsky 2008) needs, per (u, i), a preference p_ui in {0, 1}
and a confidence c_ui = 1 + alpha * r_ui, where r_ui >= 0 is the *strength* of the
evidence. Here r_ui is built from all events e of user u on item i before the cutoff T:

    raw_ui = sum_e  w(type_e) * 2^(-(T - t_e) / h)          (weight x recency decay)
    r_ui   = log(1 + raw_ui)                                 (saturation)

- w(type) says how strongly an action signals interest: a save says more than a view.
  The defaults below are priors, not truths: retraining compares "ratings only" against
  "all signals" on validation data and keeps whichever ranks better.
- The half-life h makes a visit 2 years ago count less than one last month (tastes
  drift). h = None disables decay.
- log(1 + x) is concave, so the 20th view adds far less than the first. Hu et al. use
  the same form, and it stops a few hyperactive pairs dominating the loss.

Negative evidence is handled separately, because ALS has no notion of "negative
confidence": a pair is BLOCKED when the user's latest negative action (dismiss, unsave,
or a rating <= 2) is more recent than their latest positive one. Blocked pairs get
r_ui = 0 (so p_ui = 0, the same as unobserved) and are excluded from recommendation.
A save after a dismiss unblocks the pair: the most recent action wins.

What is NOT negative: impressions without a click, and every unobserved pair. Missing
behaviour is never treated as dislike (impressions get weight 0 by default; they are
kept in the data for position-bias work, not used as negatives).

Leakage: only events strictly before T are used, and T is the start of the validation
window when evaluating. Each event's decay is also measured from T, never from "now".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.data.filters import IdEncoder

DEFAULT_RATING_WEIGHTS = {5: 1.0, 4: 0.75}
DEFAULT_EVENT_WEIGHTS = {
    "tip": 0.3,
    "impression": 0.0,
    "view": 0.1,
    "click": 0.25,
    "save": 1.0,
}
NEGATIVE_EVENTS = ("dismiss", "unsave")


@dataclass(frozen=True)
class SignalConfig:
    rating_weights: dict[int, float] = field(default_factory=lambda: dict(DEFAULT_RATING_WEIGHTS))
    event_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_EVENT_WEIGHTS))
    negative_rating_max: int = 2
    half_life_days: float | None = 365.0

    def __post_init__(self) -> None:
        weights = [*self.rating_weights.values(), *self.event_weights.values()]
        if any(w < 0 for w in weights):
            raise ValueError("weights must be >= 0; negatives are expressed by blocking")
        if self.half_life_days is not None and self.half_life_days <= 0:
            raise ValueError("half_life_days must be positive or None")
        if self.negative_rating_max >= min(self.rating_weights, default=6):
            raise ValueError("a rating cannot be both positive and negative")

    def as_dict(self) -> dict:
        return {
            "rating_weights": {str(k): v for k, v in self.rating_weights.items()},
            "event_weights": dict(self.event_weights),
            "negative_rating_max": self.negative_rating_max,
            "half_life_days": self.half_life_days,
        }


@dataclass
class SignalMatrices:
    strength: sp.csr_matrix  # r_ui >= 0; input to ALSRecommender.fit
    blocked: sp.csr_matrix  # 1 where the latest action on the pair was negative
    n_events_used: int
    by_kind: dict[str, int]


def collect_events(
    interactions: pd.DataFrame,
    implicit_events: pd.DataFrame | None = None,
    app_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One long table: user_id, business_id, kind, ts, rating (ratings only).

    A rating's time is the pair's last_ts: when the current (latest) rating was given.
    """
    parts = [
        pd.DataFrame(
            {
                "user_id": interactions["user_id"].astype(str),
                "business_id": interactions["business_id"].astype(str),
                "kind": "rating",
                "ts": pd.to_datetime(interactions["last_ts"]),
                "rating": interactions["rating"].astype("int16"),
            }
        )
    ]
    for ev, ts_col in ((implicit_events, "event_ts"), (app_events, "event_ts")):
        if ev is not None and len(ev):
            parts.append(
                pd.DataFrame(
                    {
                        "user_id": ev["user_id"].astype(str),
                        "business_id": ev["business_id"].astype(str),
                        "kind": ev["event_type"].astype(str),
                        "ts": pd.to_datetime(ev[ts_col]),
                        "rating": np.int16(0),
                    }
                )
            )
    out = pd.concat(parts, ignore_index=True)
    out["ts"] = out["ts"].astype("datetime64[ms]")
    return out


def extend_encoder(enc: IdEncoder, events: pd.DataFrame, cutoff: pd.Timestamp) -> IdEncoder:
    """Add users who only have non-rating signals before the cutoff (tips, app events).

    Items are NOT extended: the item set (and its k-core) stays defined by the training
    ratings. Extra users only add rows, which can improve the item factors; they are
    never evaluated, because evaluation users are the warm users of the rating split.
    """
    early = events[(events["ts"] < cutoff) & events["business_id"].isin(enc.item_ids)]
    extra = sorted(set(early["user_id"]) - set(enc.user_ids))
    if not extra:
        return enc
    return IdEncoder(
        user_ids=pd.Index([*enc.user_ids, *extra], name=enc.user_ids.name),
        item_ids=enc.item_ids,
    )


def build_signal_matrices(
    events: pd.DataFrame,
    enc: IdEncoder,
    *,
    cutoff: pd.Timestamp,
    config: SignalConfig | None = None,
) -> SignalMatrices:
    cfg = config or SignalConfig()
    shape = (enc.n_users, enc.n_items)
    ev = events[events["ts"] < cutoff]
    ev = enc.transform(ev)  # drops users/items unknown to the encoder
    if ev.empty:
        empty = sp.csr_matrix(shape, dtype=np.float64)
        return SignalMatrices(empty, empty.copy(), 0, {})

    is_rating = (ev["kind"] == "rating").to_numpy()
    rating = ev["rating"].to_numpy()
    weight = np.where(
        is_rating,
        pd.Series(rating).map(cfg.rating_weights).fillna(0.0).to_numpy(),
        ev["kind"].map(cfg.event_weights).fillna(0.0).to_numpy(),
    )
    negative = np.where(
        is_rating, rating <= cfg.negative_rating_max, ev["kind"].isin(NEGATIVE_EVENTS)
    )
    positive = (weight > 0) & ~negative

    age_days = (cutoff - ev["ts"]).dt.total_seconds().to_numpy() / 86_400.0
    decay = (
        np.ones(len(ev)) if cfg.half_life_days is None else 0.5 ** (age_days / cfg.half_life_days)
    )

    frame = pd.DataFrame(
        {
            "u": ev["user_idx"].to_numpy(),
            "i": ev["item_idx"].to_numpy(),
            "contrib": np.where(positive, weight * decay, 0.0),
            "pos_ts": np.where(positive, ev["ts"].to_numpy(), np.datetime64("NaT", "ms")),
            "neg_ts": np.where(negative, ev["ts"].to_numpy(), np.datetime64("NaT", "ms")),
        }
    )
    pair = frame.groupby(["u", "i"], sort=True).agg(
        raw=("contrib", "sum"), last_pos=("pos_ts", "max"), last_neg=("neg_ts", "max")
    )
    # Blocked: a negative action exists and no positive action came after it.
    blocked = pair["last_neg"].notna() & ~(pair["last_pos"] > pair["last_neg"])
    keep = (pair["raw"] > 0) & ~blocked

    u = pair.index.get_level_values("u").to_numpy()
    i = pair.index.get_level_values("i").to_numpy()
    strength = sp.csr_matrix(
        (np.log1p(pair["raw"].to_numpy()[keep]), (u[keep], i[keep])), shape=shape
    )
    blocked_m = sp.csr_matrix((np.ones(int(blocked.sum())), (u[blocked], i[blocked])), shape=shape)
    kinds = ev["kind"].where(~is_rating, "rating_" + pd.Series(rating, index=ev.index).astype(str))
    return SignalMatrices(
        strength=strength,
        blocked=blocked_m,
        n_events_used=int((positive | negative).sum()),
        by_kind={str(k): int(v) for k, v in kinds.value_counts().sort_index().items()},
    )
