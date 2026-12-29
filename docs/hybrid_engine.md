# The hybrid recommendation engine

Code: `src/hungrezy_ml/recsys/candidates.py`, `recsys/normalization.py`, `recsys/hybrid_engine.py`,
`recsys/context.py`, `evaluation/hybrid_study.py`. Served through `service/engine.py`.
Tests: `tests/test_hybrid_engine.py`.

The numbers quoted below come from the **synthetic** study world, not from Yelp. They show
that the machinery works and where it does not help. Real-data results are still blocked on
the raw files.

## 1. Two stages: candidates, then ranking

Scoring every restaurant with every model and sorting is fine for a few thousand places.
It does not scale, and it hides which model brought a place in. So the engine works in two stages:

1. **Candidate generation.** Each source nominates its top N eligible restaurants
   (`candidates_per_source`, default 100). The sources are:

   | Source | Score | Can't score (NaN) | Unavailable (None) |
   |---|---|---|---|
   | `content` | cosine to the user's TF-IDF profile (history + onboarding tokens) | places with no text | no history and no preferences |
   | `cf` | item-KNN: history row · item-similarity | places with no training interactions | no history |
   | `mf` | ALS: user vector · item vector (fold-in for app users) | places with a zero factor (never seen) | no history |
   | `popularity` | Bayesian-shrunk popularity | — | — |
   | `geo` | distance decay G(d) | places outside the radius | no location |

2. **Merge.** The lists are unioned and duplicates removed. Each candidate keeps
   every source's raw score (a pool × source matrix) and a flag for which sources
   nominated it. That flag is how a response says "brought in by geo" while the score
   still uses every source.

3. **Ranking.** Every candidate is scored by every component, including sources that
   did not nominate it. Context features (`price`, `cuisine`, `rating`, `time`) score
   but never nominate (`nominates=False`).

Restaurants the user already visited, and anything the caller excludes, are not
eligible. With a location and no radius, places farther than `max_distance_km`
(default 100 km) are not eligible either. Without that limit, an additive blend would
let a famous place in another city outrank everything nearby.

## 2. Normalisation (`normalization.py`)

The raw scales are not comparable: cosine is in [−1, 1], ALS dot products are unbounded,
and popularity is a count. Before blending, each component is mapped to [0, 1]
within the candidate pool:

| Method | Formula | Pros | Cons |
|---|---|---|---|
| min-max | (x − min) / (max − min) | keeps gaps between scores | one outlier squashes the rest; the top always gets 1, even when it is weak |
| rank | (rank − 1) / (n − 1), ties averaged | robust to outliers | throws away the size of gaps |
| percentile | F(x) = (#ref < x + ½ #ref = x) / n_ref | 0.9 means the same in every list | needs a reference sample per component |
| z-score | (x − μ) / σ | standard | unbounded, so not used in the blend |

Edge cases are handled explicitly:
- NaN stays NaN.
- A constant row maps to 0.5. "Every candidate equal" carries no information, so it neither helps nor hurts.
- ±inf raises an error.

Percentile references are each component's scores for a sample of training users.
Bounded scores (geo, price, cuisine, rating, time) are already on [0, 1] and pass
through unchanged when no reference is given.

## 3. The weighted blend (`hybrid_engine.py`)

    S(u, i) = Σ_c w_c · x̃_c(u, i),     w_c ≥ 0,  Σ_c w_c = 1

Here x̃_c is the normalised score of component c ∈ {content, cf, mf, popularity, geo,
price, cuisine, rating, time}.
- **Weight constraint.** Weights are projected onto the simplex: negatives are rejected and the rest rescaled to sum to 1. This keeps S on [0, 1] and makes weights comparable across configs.
- **Unavailable components.** If a component is unavailable for this user (None, or NaN for every candidate), its weight is dropped and the rest renormalised. A user without a location is ranked as if geo had weight 0, not as if every place were 0 km away.

### Missing scores for one restaurant

A component can know most candidates but not some. For example, MF has no vector for a
restaurant that opened after training. Three policies, chosen on validation:

| Policy | Rule | Effect |
|---|---|---|
| `typical` (default) | fill with the component's median **over the whole catalogue**, before normalising | the place is treated as "average" for that model |
| `zero` | fill with 0 after normalising | the place is treated as "the worst" for that model |
| `renormalize` | per candidate, rescale the weights over the components that know it | the place is judged only on what is known; it may be lucky |

The obvious alternative, the median of the *pool*, was tried and rejected. The pool is
the top of each list, so its median is a high score. New restaurants got it for free:
MF and CF were putting new places in top-10 lists without knowing anything about them.
With the catalogue median, MF-only and CF-only place 0 new restaurants in the top 10.
The hybrid still reaches them through content and geo (65 slots, 7 hits in the study).

### Weight tuning

The weights are chosen on the **validation** window, never on test:
1. An exhaustive grid over the five core weights, step 0.1. That gives C(14, 4) = 1001 points: stars and bars, 10 units in 5 bins.
2. Coordinate ascent over all nine components, starting from the best grid point.

The objective is mean NDCG@10 over validation users. The evaluator scores every user's
padded pool at once. A test checks that it ranks exactly like `HybridRecommender.recommend`,
so tuned weights mean the same thing when served. IDCG uses all of a user's held-out
positives, including ones the candidate stage missed, so a weak candidate stage is penalised.

Selection grid in the study (validation NDCG@10):
- min-max/typical 0.2350, min-max/zero 0.2332, rank/zero 0.2292, percentile 0.2203.
- Chosen: min-max, typical, with weights content 0.17, cf 0.17, mf 0.40, popularity 0.09, geo 0.17, context 0.

On test, percentile was in fact the only variant significantly above MF-only:
+0.0075, 95 % CI [0.0002, 0.0152]. The validation-chosen hybrid gained +0.0049, CI
[−0.016, 0.025], which is not significant. We keep the validation choice. Picking the
winner on test would be leakage.

## 4. Context features (`context.py`)

**Distance.** We use the haversine great-circle distance with the numerically stable atan2 form:

    a = sin²(Δφ/2) + cos φ₁ cos φ₂ sin²(Δλ/2)
    d = 2R · atan2(√a, √(1 − a)),     R = 6371.0088 km (mean Earth radius)

The arcsin form loses precision near antipodal points.

**Distance decay.** G(d) turns distance in **kilometres** into a [0, 1] relevance. τ is in km:

| Kind | G(d) | Meaning of τ |
|---|---|---|
| exponential | exp(−d/τ) | G(τ) = e⁻¹; half-distance τ ln 2 |
| gaussian | exp(−d²/(2τ²)) | flat near home, falls fast after τ |
| inverse | 1 / (1 + d/τ) | heavy tail: far places never reach 0 |

The service default is exponential with τ = 5 km (`DEFAULT_TAU_KM`). The retrain should
replace it with a value fitted on real visits.

**Estimating τ, and why the naive estimate is wrong.**
The naive estimate treats observed travel distances as exponential and takes their mean (the MLE)
or median/ln 2. That measures how far people travel. It does not measure how fast
preference decays: the number of restaurants at distance d grows like 2πd (a ring), so
even with a steep decay many visits land far away. In the study the naive τ is
4.2 / 5.6 km against a planted 3.0.

The fix is to model the choice. The probability that a user at h picks i among the
places J still available:

    P(i | h) = G(d_hi) / Σ_{j∈J} G(d_hj)

This is a conditional logit, the per-restaurant decay. `fit_distance_decay` maximises its
log-likelihood over log τ (bounded search, log-sum-exp over masked choice sets). Two refinements:
- **Plackett–Luce exclusion.** A user's earlier visits are removed from J, because a place already chosen cannot be chosen again as a new place.
- **Strata.** The choice set can be restricted to the same cuisine, so "only sushi lovers visit that far sushi bar" is not read as distance tolerance.

In a distance-only world the fit recovers τ = 3.08 for a planted 3.0. A test checks this
within 10 %. With taste and quality in play, the factors the model omits push it up to
3.66: places far away that were still chosen were usually chosen for being good.
So the choice model supplies candidates for τ and kind, and **validation NDCG makes
the final choice**. In the study the choice-model shapes ranked exponential > gaussian >
inverse by log-likelihood, and the validation grid chose exponential, τ = 3.0. The
validation differences between decays were small (0.2215–0.2358), except that very short
τ (1 km) clearly hurt.

**Other features.** Each is on [0, 1], with NaN for unknown:
- **Price compatibility.** 1 − |p − nearest preferred level| / 3. Unknown if the user stated no levels or the place has no price.
- **Cuisine preference.** Weighted share of the user's history and onboarding picks with each cuisine (onboarding counts ×2). A place scores its best-matching cuisine.
- **Rating.** Bayesian average (v·R̄ + m·C)/(v + m), m = 20, mapped from 1–5 stars to 0–1. A 5-star place with one review is pulled toward the prior.
- **Time of day.** A place's (smoothed, recency-weighted) check-ins in the user's local hour divided by its busiest hour. Unavailable without an hour or check-in data.
- **Recency.** Interactions are weighted 0.5^(age / half-life). This feeds every source's view of the history.

**Leakage rule.** Yelp's `stars` and `review_count` are an end-of-data snapshot. Using
them offline lets the model see the future. In the study a tuned blend put weight ≈ 0.4
on rating until we recomputed stars and counts from **training** ratings only. With that
fix, the tuned rating weight is 0.

## 5. Diversity: MMR

Maximal marginal relevance builds the list greedily:

    next = argmax_{i ∉ S}  λ · rel(i) − (1 − λ) · max_{j ∈ S} sim(i, j)

- rel is the blended score, min-max scaled over the top `mmr_pool` candidates.
- Similarity is 1 for two branches of the same chain (same normalised name). Otherwise it is a weighted mean of cuisine Jaccard (0.5), embedding cosine (0.3) and closeness exp(−d / 1 km) (0.2).
- λ = 1 is plain relevance. The API's `diversity` is 1 − λ.

Study (test):

| λ | NDCG@10 | cuisine diversity | near-duplicate pair share |
|---|---|---|---|
| 1.0 | 0.1841 | 0.521 | 0.0033 |
| 0.9 | 0.1794 | 0.567 | 0.0027 |
| 0.7 | 0.1735 | 0.705 | 0.0015 |
| 0.5 | 0.1495 | 0.880 | 0.0004 |

Diversity costs relevance, as expected. So the default is λ = 1 and the client opts in.

## 6. Cold start

| Who | Strategy label | What ranks them |
|---|---|---|
| New user with onboarding answers | `new_user_onboarding` | content (cuisines, price, dietary tokens) + popularity + geo + context |
| New user, nothing known | `new_user_popularity` | popularity + rating (+ geo and time if sent) |
| Few interactions (< `sparse_below` = 5) | `sparse_user` | all sources, CF/MF shrunk (below) |
| Everyone else | `personalized` | all sources at the configured weights |

**Credibility shrinkage for sparse users.** A CF or MF estimate from n interactions is
noisy, so its weight is multiplied by

    c(n) = n / (n + k0)        (k0 = 5: half weight at 5 interactions)

This is the same idea as Bühlmann credibility. The weight it loses goes to content and
popularity, in proportion to their weights. If both are at 0, it goes to the remaining components.
If only CF and MF are configured, nothing is shrunk. Users with a training row
count as n ≥ `sparse_below`.

**New restaurants.** These have no interactions. CF and MF cannot score them, and the typical fill gives
them an average score from those models. They are reached through content (metadata) and geo.

Study, new users (156, test):

| Variant | NDCG@10 |
|---|---|
| popularity only | 0.154 |
| popularity + geo | 0.177 |
| onboarding content only | 0.194 |
| hybrid cold start | 0.265 |

**An honest negative result.** We simulated sparse users by cutting 300 warm users to
their 1, 2 or 4 most recent positives. Shrinkage with k0 = 5 helped only at n = 1
(0.111 vs 0.109). It **hurt** at n = 2 (0.104 vs 0.121) and n = 4 (0.132 vs 0.145).
In the synthetic world, MF fold-in from two places is already informative, so k0 = 5
is too cautious there. The default stays configurable (`sparse_k0`) and should be tuned on
the real data's validation window before it is trusted. It is not a settled choice.

## 7. Serving

- `ModelBundle` stores the item-KNN model and the `HybridConfig` (`as_dict()`). Bundles saved before this change have no KNN; they still load and serve without the `cf` source.
- `POST /v1/recommendations` accepts an optional `context`:
  - `latitude`/`longitude`, given together;
  - `radius_km`, which requires a location;
  - `hour` (0–23, the user's local hour);
  - `diversity` (0–1).

  The backend (HUNGREZY-B `ml.contract.ts`) sends the feed's location, radius, hour and diversity.
- Run the study: `uv run python -m hungrezy_ml.evaluation.hybrid_study --synthetic`, or `--sample N` on processed Yelp data. The report goes to `reports/hybrid_study.<suffix>/`.
