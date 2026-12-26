"""Review sentiment, overall and per aspect, learned from the reviews' own star ratings.

    uv run python -m hungrezy_ml.nlp.sentiment [--sample N] [--train-max 200000]

Why, when every review already has stars: stars are one number per review. The text
says WHAT was good or bad. "Amazing food, rude waiter" is 3 stars either way, but it
tells a user who cares about food something different from one who cares about service.

Weak supervision (no hand labels exist)
    label = 1 if stars >= 4, 0 if stars <= 2; 3-star reviews are left out as ambiguous.
    The model learns which words predict a good or bad review. It is then applied to
    single sentences, which is a domain shift (training documents are whole reviews), so
    aspect scores are comparative signals, not calibrated probabilities.

Model: TF-IDF over word 1-2-grams + L2-regularised logistic regression,
    P(positive | x) = sigma(w . x + b),  minimising  sum log-loss + ||w||^2 / (2C)
    Bigrams carry simple negation ("not good", "never again"). sublinear tf (1 + log tf)
    stops one repeated word dominating a review. class_weight="balanced" reweights the
    classes, because Yelp reviews skew positive.

Aspects: a sentence mentioning an aspect keyword (e.g. "waiter" -> service) is scored by
    the model; a restaurant's aspect score is a Bayesian average over its sentences,
        A_ia = (sum_s p_s + m * mu_a) / (n_ia + m)
    which pulls places with few mentions towards the global aspect mean mu_a. This is the
    same shrinkage as the weighted rating in recsys/popularity.py.

Leakage: the model is fitted on reviews before a time cutoff and its quality (ROC AUC,
accuracy) is measured on reviews after it.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

log = logging.getLogger(__name__)

# fmt: off
ASPECTS: dict[str, tuple[str, ...]] = {
    "food": (
        "food", "taste", "tasty", "flavor", "flavour", "flavors", "dish", "dishes",
        "meal", "delicious", "bland", "fresh", "portion", "portions", "cooked",
    ),
    "service": (
        "service", "staff", "waiter", "waitress", "server", "servers", "rude",
        "friendly", "attentive", "host", "hostess", "manager", "bartender",
    ),
    "value": (
        "price", "prices", "priced", "pricey", "expensive", "cheap", "value",
        "worth", "overpriced", "affordable", "cost", "deal",
    ),
    "ambience": (
        "atmosphere", "ambience", "ambiance", "decor", "music", "vibe", "cozy",
        "noisy", "loud", "clean", "dirty", "seating", "patio",
    ),
    "wait": (
        "wait", "waited", "waiting", "slow", "quick", "line", "minutes",
        "reservation", "seated", "forever",
    ),
}
# fmt: on
_WORD = re.compile(r"[a-z']+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_KEYWORD_TO_ASPECT = {w: a for a, words in ASPECTS.items() for w in words}


def weak_labels(stars: Sequence[float] | np.ndarray) -> np.ndarray:
    """1 for >= 4 stars, 0 for <= 2, -1 (unused) for 3 or missing."""
    s = np.asarray(stars, dtype=np.float64)
    return np.where(s >= 4, 1, np.where(s <= 2, 0, -1))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text or "") if s.strip()]


def aspect_sentences(text: str) -> list[tuple[str, str]]:
    """(aspect, sentence) for every sentence that mentions an aspect keyword."""
    out = []
    for sent in split_sentences(text):
        found = {
            _KEYWORD_TO_ASPECT[w] for w in _WORD.findall(sent.lower()) if w in _KEYWORD_TO_ASPECT
        }
        out.extend((a, sent) for a in sorted(found))
    return out


@dataclass
class SentimentModel:
    c: float = 4.0
    min_df: int = 2
    max_features: int = 200_000
    seed: int = 0
    vectorizer_: TfidfVectorizer | None = field(default=None, repr=False)
    clf_: LogisticRegression | None = field(default=None, repr=False)

    def fit(self, texts: Sequence[str], stars: Sequence[float]) -> SentimentModel:
        y = weak_labels(stars)
        keep = y >= 0
        texts = [t for t, k in zip(texts, keep, strict=True) if k]
        y = y[keep]
        if len(set(y.tolist())) < 2:
            raise ValueError("need both positive (>= 4) and negative (<= 2) reviews")
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        x = self.vectorizer_.fit_transform(texts)
        # sklearn >= 1.10 names the penalty strength alpha = 1 / C.
        self.clf_ = LogisticRegression(
            alpha=1.0 / self.c, class_weight="balanced", max_iter=2000, random_state=self.seed
        ).fit(x, y)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if self.vectorizer_ is None or self.clf_ is None:
            raise RuntimeError("fit the model first")
        if len(texts) == 0:
            return np.zeros(0)
        return self.clf_.predict_proba(self.vectorizer_.transform(texts))[:, 1]

    def top_terms(self, n: int = 15) -> dict[str, list[str]]:
        """The most positive and most negative n-grams: a sanity check on what was learned."""
        terms = self.vectorizer_.get_feature_names_out()
        order = np.argsort(self.clf_.coef_[0])
        return {"positive": terms[order[::-1][:n]].tolist(), "negative": terms[order[:n]].tolist()}

    def evaluate(self, texts: Sequence[str], stars: Sequence[float]) -> dict[str, float]:
        y = weak_labels(stars)
        keep = y >= 0
        texts = [t for t, k in zip(texts, keep, strict=True) if k]
        y = y[keep]
        p = self.predict_proba(texts)
        both = len(set(y.tolist())) == 2
        return {
            "n": len(y),
            "positive_share": float(y.mean()) if len(y) else float("nan"),
            "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
            "accuracy": float(accuracy_score(y, p >= 0.5)) if len(y) else float("nan"),
        }


class SentimentAggregator:
    """Streams reviews batch by batch and keeps per-restaurant sums, so memory stays
    proportional to the number of restaurants, not reviews."""

    def __init__(self, model: SentimentModel) -> None:
        self.model = model
        self._sums: dict[tuple[str, str], float] = {}
        self._counts: dict[tuple[str, str], int] = {}

    def _add(self, key: tuple[str, str], p: float) -> None:
        self._sums[key] = self._sums.get(key, 0.0) + p
        self._counts[key] = self._counts.get(key, 0) + 1

    def update(self, business_ids: Iterable[str], texts: Sequence[str]) -> None:
        business_ids = list(business_ids)
        for b, p in zip(business_ids, self.model.predict_proba(texts), strict=True):
            self._add((b, "overall"), float(p))
        pairs = [
            (b, a, s)
            for b, t in zip(business_ids, texts, strict=True)
            for a, s in aspect_sentences(t)
        ]
        if pairs:
            probs = self.model.predict_proba([s for _, _, s in pairs])
            for (b, a, _), p in zip(pairs, probs, strict=True):
                self._add((b, a), float(p))

    def result(self, *, prior_strength: float = 5.0) -> pd.DataFrame:
        """One row per restaurant: shrunk score and mention count per aspect (and overall)."""
        if prior_strength < 0:
            raise ValueError("prior_strength must be >= 0")
        cols = ["overall", *ASPECTS]
        if not self._counts:
            return pd.DataFrame(
                columns=["business_id"] + [f"{c}{s}" for c in cols for s in ("_score", "_n")]
            )
        keys = pd.MultiIndex.from_tuples(list(self._counts), names=["business_id", "aspect"])
        df = pd.DataFrame(
            {"sum": [self._sums[k] for k in keys], "n": [self._counts[k] for k in keys]}, index=keys
        )
        mu = df.groupby(level="aspect")["sum"].sum() / df.groupby(level="aspect")["n"].sum()
        prior = mu.reindex(df.index.get_level_values("aspect")).to_numpy()
        df["score"] = (df["sum"] + prior_strength * prior) / (df["n"] + prior_strength)
        # Each (business, aspect) pair occurs once, so the pivot's mean aggregates nothing.
        wide = df.reset_index().pivot_table(
            index="business_id", columns="aspect", values=["score", "n"], aggfunc="mean"
        )
        out = pd.DataFrame(index=wide.index)
        for c in cols:
            score = wide["score"][c] if c in wide["score"] else pd.Series(np.nan, index=wide.index)
            n = wide["n"][c] if c in wide["n"] else pd.Series(0, index=wide.index)
            # No mention of an aspect: score unknown (NaN), not average. Never invent evidence.
            out[f"{c}_score"] = score.astype("float32")
            out[f"{c}_n"] = n.fillna(0).astype("int32")
        return out.reset_index().sort_values("business_id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs the real data
    import joblib
    import pyarrow.parquet as pq

    from hungrezy_ml.config import get_paths
    from hungrezy_ml.data.loaders import entity_path
    from hungrezy_ml.data.pipeline import load_processed

    p = argparse.ArgumentParser(description="Fit review sentiment and score restaurants.")
    p.add_argument("--sample", type=int)
    p.add_argument("--train-max", type=int, default=200_000)
    p.add_argument("--eval-max", type=int, default=50_000)
    p.add_argument("--cutoff-quantile", type=float, default=0.8)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = get_paths().ensure()
    rest = set(load_processed("restaurants", sample=a.sample, paths=paths)["business_id"])
    src = pq.ParquetFile(entity_path("review", sample=a.sample, paths=paths))
    cols = ["business_id", "stars", "date", "text"]

    def batches():
        for rb in src.iter_batches(batch_size=50_000, columns=cols):
            df = rb.to_pandas()
            yield df[df["business_id"].isin(rest)]

    dates = pd.concat(b["date"] for b in batches())
    cutoff = dates.quantile(a.cutoff_quantile)
    n_before, n_after = int((dates < cutoff).sum()), int((dates >= cutoff).sum())
    rng = np.random.default_rng(0)
    p_train, p_eval = (
        min(1.0, a.train_max / max(n_before, 1)),
        min(1.0, a.eval_max / max(n_after, 1)),
    )
    train, held = [], []
    for b in batches():
        before = b["date"] < cutoff
        train.append(b[before & (rng.random(len(b)) < p_train)])
        held.append(b[~before & (rng.random(len(b)) < p_eval)])
    train, held = pd.concat(train), pd.concat(held)
    model = SentimentModel().fit(train["text"].tolist(), train["stars"].to_numpy())
    metrics = {
        "cutoff": str(cutoff),
        "train_reviews": len(train),
        "heldout": model.evaluate(held["text"].tolist(), held["stars"].to_numpy()),
        "top_terms": model.top_terms(),
    }
    log.info("held-out sentiment: %s", metrics["heldout"])
    agg = SentimentAggregator(model)
    # Restaurant profiles use all reviews. They feed serving and explanations only; using
    # them inside an offline-evaluated ranker would need the same time cutoff as the labels.
    for b in batches():
        agg.update(b["business_id"], b["text"].fillna("").tolist())
    suffix = f".sample{a.sample}" if a.sample else ""
    agg.result().to_parquet(paths.data_processed / f"restaurant_sentiment{suffix}.parquet")
    joblib.dump(model, paths.models / f"sentiment{suffix}.joblib", compress=3)
    (paths.reports / f"sentiment_metrics{suffix}.json").write_text(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
