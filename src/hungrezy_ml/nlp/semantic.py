"""Free-text restaurant search: "cozy place for spicy noodles with outdoor seating".

Keyword search fails on synonyms: "noodles" should find a ramen bar that never says
"noodles". Semantic search embeds the query and every restaurant in one vector space
and ranks by cosine similarity.

Embedder used here: LSA (latent semantic analysis, Deerwester et al. 1990)
    X = TF-IDF matrix (restaurants x terms), then the truncated SVD  X ~ U_d S_d V_d^T.
    A document or query x (a TF-IDF row) is embedded as  e(x) = x V_d,  then L2-normalised.
    Terms that occur in similar documents ("ramen", "noodles", "pho") get similar rows in
    V_d, so a query can match a restaurant that shares none of its words. The rank d
    trades detail for generalisation. The SVD is our own randomized_svd (Halko et al.).

Why LSA rather than a sentence transformer: it needs no PyTorch (about 2-3 GB), trains
in seconds on the catalogue, and is fully inspectable. The `Embedder` protocol is the
seam: a sentence-transformer class with the same fit/transform replaces it without
touching the index or the API.

Documents: name, categories, cuisines and attributes in words ("outdoor seating",
"full bar"), optionally plus aspect words from review sentiment.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from hungrezy_ml.recsys.mf import randomized_svd

_BOOL_PHRASES = {
    "delivery": "delivery",
    "takeout": "takeout take out",
    "outdoor_seating": "outdoor seating patio",
    "good_for_kids": "kid friendly family",
    "reservations": "reservations",
    "wheelchair_accessible": "wheelchair accessible",
}
_PRICE_WORDS = {
    1: "cheap inexpensive budget",
    2: "moderate",
    3: "pricey upscale",
    4: "expensive fine dining",
}


class Embedder(Protocol):
    def fit(self, docs: Sequence[str]) -> Embedder: ...

    def transform(self, docs: Sequence[str]) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


@dataclass
class LsaEmbedder:
    dim: int = 128
    seed: int = 0
    vectorizer_: TfidfVectorizer | None = field(default=None, repr=False)
    components_: np.ndarray | None = field(default=None, repr=False)  # V_d, terms x d

    def fit(self, docs: Sequence[str]) -> LsaEmbedder:
        self.vectorizer_ = TfidfVectorizer(
            sublinear_tf=True, stop_words="english", strip_accents="unicode", ngram_range=(1, 2)
        )
        x = self.vectorizer_.fit_transform(docs)
        rank = max(1, min(self.dim, min(x.shape) - 1)) if min(x.shape) > 1 else 1
        _, _, vt = randomized_svd(x, rank, n_iter=7, seed=self.seed)
        self.components_ = vt.T
        return self

    def transform(self, docs: Sequence[str]) -> np.ndarray:
        if self.vectorizer_ is None:
            raise RuntimeError("fit the embedder first")
        return _l2(np.asarray(self.vectorizer_.transform(docs) @ self.components_))


def restaurant_text(row: pd.Series) -> str:
    parts = [str(row.get("name") or "")]
    for col in ("categories", "cuisines"):
        vals = row.get(col)
        if vals is not None and not (isinstance(vals, float) and np.isnan(vals)):
            parts.extend(str(v) for v in list(vals))
    for col, phrase in _BOOL_PHRASES.items():
        v = row.get(col)  # may be bool, numpy bool or pandas NA
        if v is not None and not pd.isna(v) and bool(v):
            parts.append(phrase)
    for col in ("alcohol", "noise_level", "wifi"):
        v = row.get(col)
        if isinstance(v, str) and v:
            parts.append(f"{col.replace('_', ' ')} {v.replace('_', ' ')}")
    price = row.get("price_range")
    if price is not None and not pd.isna(price) and int(price) in _PRICE_WORDS:
        parts.append(_PRICE_WORDS[int(price)])
    return " ".join(parts)


class SemanticIndex:
    """Embeddings for every restaurant, in the bundle's item order."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or LsaEmbedder()

    def fit(
        self, restaurants: pd.DataFrame, extra_text: Sequence[str] | None = None
    ) -> SemanticIndex:
        docs = [restaurant_text(r) for _, r in restaurants.iterrows()]
        if extra_text is not None:
            docs = [f"{d} {e}" for d, e in zip(docs, extra_text, strict=True)]
        self.embedder.fit(docs)
        self.embeddings_ = self.embedder.transform(docs)
        return self

    def query_scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query to every restaurant, in [-1, 1]."""
        if not query.strip():
            raise ValueError("query is empty")
        return self.embeddings_ @ self.embedder.transform([query])[0]
