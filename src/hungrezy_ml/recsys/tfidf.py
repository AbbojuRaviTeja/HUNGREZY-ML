"""TF-IDF vectorisation and cosine similarity, implemented from scratch.

Notation: documents d (one per restaurant), terms t (category or attribute tokens),
N documents, df(t) = number of documents containing t, tf(t, d) = count of t in d.

    idf(t)       = ln( (1 + N) / (1 + df(t)) ) + 1          (smoothed; never zero or inf)
    w(t, d)      = tf(t, d) * idf(t)
    x_d          = w(., d) / ||w(., d)||_2                    (L2-normalised row)
    cos(x_a, x_b) = x_a . x_b / (||x_a|| ||x_b||) = x_a . x_b  when rows are unit length

Intuition: a term that appears in every restaurant ("Restaurants") tells us nothing, so it
gets the lowest idf. A rare term ("Ethiopian") is distinctive, so it is weighted up.

The smoothing matches scikit-learn's TfidfVectorizer(smooth_idf=True, norm="l2"), and a
test checks that this implementation gives identical numbers.

Complexity: fit O(total tokens); transform gives a sparse N x V matrix. Similarity of all
pairs, X X^T, costs O(N^2) in the worst case; compute it per query row instead.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import scipy.sparse as sp


class TfidfFromScratch:
    def __init__(self, min_df: int = 1) -> None:
        if min_df < 1:
            raise ValueError("min_df must be >= 1")
        self.min_df = min_df

    def fit(self, docs: Sequence[Iterable[str]]) -> TfidfFromScratch:
        docs = [list(d) for d in docs]
        df = Counter(t for d in docs for t in set(d))
        terms = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocabulary_ = {t: j for j, t in enumerate(terms)}
        n = len(docs)
        dfv = np.array([df[t] for t in terms], dtype=np.float64)
        self.idf_ = np.log((1 + n) / (1 + dfv)) + 1.0
        return self

    def transform(self, docs: Sequence[Iterable[str]]) -> sp.csr_matrix:
        if not hasattr(self, "vocabulary_"):
            raise RuntimeError("fit before transform")
        rows, cols, vals = [], [], []
        for r, d in enumerate(docs):
            for t, c in Counter(d).items():
                j = self.vocabulary_.get(t)
                if j is not None:  # unseen terms are ignored, as in scikit-learn
                    rows.append(r)
                    cols.append(j)
                    vals.append(c * self.idf_[j])
        x = sp.csr_matrix(
            (vals, (rows, cols)), shape=(len(docs), len(self.vocabulary_)), dtype=np.float64
        )
        return l2_normalize_rows(x)

    def fit_transform(self, docs: Sequence[Iterable[str]]) -> sp.csr_matrix:
        docs = [list(d) for d in docs]
        return self.fit(docs).transform(docs)


def l2_normalize_rows(x: sp.csr_matrix) -> sp.csr_matrix:
    """Divide each row by its L2 norm; all-zero rows stay zero (no division by zero)."""
    x = sp.csr_matrix(x, dtype=np.float64, copy=True)
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return sp.diags(inv) @ x


def cosine_similarity_rows(a: sp.csr_matrix, b: sp.csr_matrix) -> np.ndarray:
    """Dense cosine similarity between rows of a and rows of b (inputs need not be normalised)."""
    return np.asarray((l2_normalize_rows(a) @ l2_normalize_rows(b).T).todense())
