"""Content-based filtering: recommend restaurants similar to what the user already liked.

Item representation
    Each restaurant becomes a "document" of tokens: cuisines ("cuisine=pizza"), price
    ("price=2") and amenities ("delivery", "wifi=free"). TF-IDF gives a vector x_i.

User preference profile
    p_u = sum_{i in I_u} w_ui x_i,   w_ui = r_ui - mean_u   (mean-centred rating)
    Liked items (above the user's own average) pull the profile towards them, disliked ones
    push it away. If every weight is zero (the user gives every place the same rating), we
    fall back to w_ui = 1, since all their places are equally informative.
    Score: s_ui = cos(p_u, x_i).

Explicit preferences (onboarding: "I like Thai and Pizza, price 2") build p_u directly from
tokens, so a brand-new user gets personalised results before any rating (cold start).

Complexity: fitting is TF-IDF, O(tokens). Scoring a batch of B users: O(nnz(R_B) * V)
for the profiles plus O(B * nnz(X)) for scores.
Limitations: only recommends "more of the same" (low serendipity); only as good as the
metadata; ignores quality, which is why it is combined with other signals in the hybrid.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hungrezy_ml.recsys.base import Recommender, user_means
from hungrezy_ml.recsys.tfidf import TfidfFromScratch, l2_normalize_rows


def _norm(token: str) -> str:
    return token.strip().lower().replace(" ", "_")


def item_documents(restaurants: pd.DataFrame) -> list[list[str]]:
    """Token lists in restaurant order. Expects processed restaurants columns."""
    docs = []
    for row in restaurants.itertuples(index=False):
        # Parquet returns list columns as numpy arrays, so never rely on truthiness here.
        raw = getattr(row, "cuisines", None)
        cuisines = [] if raw is None else list(raw)
        toks = [f"cuisine={_norm(c)}" for c in cuisines]
        price = getattr(row, "price_range", None)
        if price is not None and not pd.isna(price):
            toks.append(f"price={int(price)}")
        for flag in ("delivery", "takeout", "outdoor_seating", "good_for_kids", "reservations"):
            if getattr(row, flag, None) is True:
                toks.append(flag)
        for cat in ("alcohol", "wifi", "noise_level"):
            v = getattr(row, cat, None)
            if isinstance(v, str) and v:
                toks.append(f"{cat}={_norm(v)}")
        docs.append(toks)
    return docs


def preference_tokens(cuisines: Iterable[str] = (), price_range: int | None = None) -> list[str]:
    toks = [f"cuisine={_norm(c)}" for c in cuisines]
    if price_range is not None:
        toks.append(f"price={int(price_range)}")
    return toks


class ContentBasedRecommender(Recommender):
    name = "content-tfidf"

    def __init__(self, item_docs: Sequence[Sequence[str]], *, min_df: int = 1) -> None:
        self.item_docs = [list(d) for d in item_docs]
        self.min_df = min_df

    def fit(self, train: sp.csr_matrix) -> ContentBasedRecommender:
        if train.shape[1] != len(self.item_docs):
            raise ValueError("item_docs must have one document per item column")
        self.train_ = train.tocsr()
        self.vectorizer_ = TfidfFromScratch(min_df=self.min_df)
        self.item_vectors_ = self.vectorizer_.fit_transform(self.item_docs)  # I x V, unit rows
        self.user_means_ = user_means(self.train_)
        return self

    def user_profiles(self, users: np.ndarray) -> sp.csr_matrix:
        r = self.train_[users].tocsr().astype(np.float64)
        w = r.copy()
        # Mean-centre the observed entries only; unobserved stay 0 (= no influence).
        w.data -= np.repeat(self.user_means_[users], np.diff(w.indptr))
        flat_rows = np.flatnonzero(np.abs(np.asarray(abs(w).sum(axis=1)).ravel()) < 1e-12)
        if flat_rows.size:
            w = w.tolil()
            for rr in flat_rows:
                cols = r[rr].indices
                w[rr, cols] = 1.0
            w = w.tocsr()
        return l2_normalize_rows(w @ self.item_vectors_)

    def profile_from_tokens(self, tokens: Sequence[str]) -> sp.csr_matrix:
        return self.vectorizer_.transform([list(tokens)])

    def score_profiles(self, profiles: sp.csr_matrix) -> np.ndarray:
        return np.asarray((profiles @ self.item_vectors_.T).todense(), dtype=np.float64)

    def score(self, users: np.ndarray) -> np.ndarray:
        self._check_fitted()
        users = self._check_users(users)
        return self.score_profiles(self.user_profiles(users))

    def similar_items(self, item: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Restaurant-to-restaurant similarity (cosine of TF-IDF vectors), excluding itself."""
        from hungrezy_ml.recsys.base import top_k

        self._check_fitted()
        if not 0 <= item < self.item_vectors_.shape[0]:
            raise IndexError("item index out of range")
        sims = self.score_profiles(self.item_vectors_[item])
        excl = sp.csr_matrix(([1.0], ([0], [item])), shape=sims.shape)
        return top_k(sims, k, exclude=excl)


def cuisine_similarity(restaurants: pd.DataFrame, min_restaurants: int = 5) -> pd.DataFrame:
    """Cuisine x cuisine cosine similarity from co-occurrence on the same restaurants.

    Each cuisine c is a binary vector over restaurants (1 if the restaurant lists c).
    cos(c1, c2) = |R(c1) & R(c2)| / sqrt(|R(c1)| |R(c2)|), the Ochiai coefficient.
    Used to expand onboarding choices: someone who picks "Ramen" probably likes "Japanese".
    """
    exploded = restaurants[["cuisines"]].reset_index(drop=True).explode("cuisines").dropna()
    counts = exploded["cuisines"].value_counts()
    keep = counts[counts >= min_restaurants].index
    exploded = exploded[exploded["cuisines"].isin(keep)]
    cuisines = pd.Index(sorted(keep))
    m = sp.csr_matrix(
        (
            np.ones(len(exploded)),
            (exploded.index.to_numpy(), cuisines.get_indexer(exploded["cuisines"])),
        ),
        shape=(len(restaurants), len(cuisines)),
    )
    m.data[:] = 1.0  # duplicate tags on one restaurant count once
    co = np.asarray((m.T @ m).todense(), dtype=np.float64)
    diag = np.sqrt(np.diag(co))
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = co / np.outer(diag, diag)
    return pd.DataFrame(np.nan_to_num(sim), index=cuisines, columns=cuisines)
