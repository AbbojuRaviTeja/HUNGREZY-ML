# Model evaluation and learning to rank

Code: `evaluation/metrics.py`, `evaluation/splits.py`, `evaluation/ranking_study.py`,
`evaluation/mlflow_tracking.py`, `recsys/ranking_features.py`, `recsys/ltr.py`.
Tests: `tests/test_ranking_eval.py`, `tests/test_evaluation.py`.

All numbers below come from the **synthetic** world (1500 users, 600 restaurants), not from
Yelp. Real-data results still need the raw files in `$HUNGREZY_DATA_DIR/raw/`.

```bash
uv run python -m hungrezy_ml.evaluation.ranking_study --synthetic   # or --sample N on Yelp
```

The report goes to `reports/ranking_study.<suffix>/`, and the runs go to MLflow in `reports/mlflow/`.

## 1. Data splitting

**Global temporal split.** Pick cutoffs t1 < t2 from the timestamp quantiles: train is before t1, validation is [t1, t2), test is from t2 on. The rules:

| Rule | How it is enforced |
|---|---|
| No future interactions in training | cutoffs are global, so every training row is older than every evaluation row |
| Transformations fitted on train only | ID encoding, k-core filtering, popularity, models, homes, percentile references and ranker features are all fitted on train. `FeatureStore.fit` raises `LeakageError` if its data reaches the cutoff |
| Labels only after the features | `check_label_window` raises if labels start before the feature cutoff |
| Hyperparameters on validation | blend weights, normalisation, τ, ranker settings |
| Test used once | each model is scored on test once, after the final choice |

**Restaurant stars and review counts.** Yelp's `stars` and `review_count` columns are an
end-of-data snapshot that includes the test period. Offline features recompute both from
training rows.

**Per-user temporal split.** This is leave-last-out by time, implemented as `per_user_temporal_split`: each user's last
interactions are test and the ones before are validation. It respects each user's own
timeline, and every active user gets evaluated. It does **not** respect global time.

| Split (synthetic) | Eval users | ALS NDCG@10 | Popularity NDCG@10 | Training rows after the test start |
|---|---|---|---|---|
| global | 277 | 0.234 | 0.028 | 0 % |
| per-user (last 2) | 1136 | 0.202 | 0.036 | **41 %** |

Under the per-user split, 41 % of the training rows are dated after the first test
interaction, so popularity and co-occurrence models learn from the future. Popularity's score
rises under that split even though it is evaluated on more, and harder, users. The two rows also
use different user sets, so their levels are not directly comparable.

**Decision:** the global split is the protocol, because production always predicts the future.
The per-user split is available for per-user analyses, labelled with its leakage.

## 2. Ranking metrics (top-K)

For one user, with rel_k = 1 if the item at rank k is relevant, g_k its graded relevance and
R the number of held-out relevant items:

    Precision@K = (1/K) Σ_k rel_k
    Recall@K    = (1/R) Σ_k rel_k
    DCG@K       = Σ_k (2^g_k − 1) / log2(k + 1)
    NDCG@K      = DCG@K / IDCG@K          (IDCG = DCG of the best possible list)
    AP@K        = (1/min(R, K)) Σ_k Precision@k · rel_k;   MAP@K = mean over users
    HitRate@K   = share of users with at least one relevant item in the top K

- **Gains.** `gains="exponential"` uses the stored grades (5 stars → 2, 4 stars → 1). `gains="binary"` sets g = 1, so 2¹ − 1 = 1, which is ordinary binary DCG.
- **IDCG.** It counts every held-out positive, including ones the candidate stage missed. That penalises a weak candidate stage instead of hiding it.
- **Excluded users.** Users with no relevant items are left out: they cannot show quality.
- **Significance.** Model differences are tested with a paired bootstrap over the same users. A difference counts only if its 95 % interval excludes 0.

## 3. Beyond accuracy, and rating prediction

| Metric | Definition | Why |
|---|---|---|
| Catalog coverage | \|∪ recommended\| / \|catalogue\| | does the model use the whole catalogue? |
| User coverage | share of users who received ≥ K items | does everyone get a full list? |
| Intra-list diversity | mean pairwise 1 − Jaccard(cuisines) within a list | variety in one list |
| Novelty | mean −log2(pop_i / U_train) | how unexpected the items are |
| Popularity bias | ARP (mean training popularity of recommended items); ARP lift (ARP / catalogue mean); head slots (share of slots on the top 20 % most popular items); exposure Gini | does it rich-get-richer? |
| RMSE, MAE | √mean(r − r̂)², mean \|r − r̂\| over held-out (user, item, rating) | **rating prediction only** |

**Rating prediction is a different task.** RMSE and MAE score how close a predicted star
rating is for pairs the user *did* rate. Top-K metrics score whether the user's next places
are at the top of a list chosen from the whole catalogue. A model can win one and lose the
other, so they live in separate tables.

| Synthetic test, 742 known pairs | RMSE | MAE |
|---|---|---|
| global mean | 0.977 | 0.832 |
| baseline biases | 0.959 | 0.793 |
| biased MF | 0.957 | 0.794 |

Biased MF barely improves on the bias baseline for rating prediction, yet MF is the
strongest single source for ranking (section 5). This is the textbook gap between the two tasks.

## 4. Learning to rank with LightGBM

**Dataset.** There is one row per (request, candidate). The candidates are exactly the hybrid
engine's merged pool, so the ranker and the weighted blend reorder the same items.

| Feature | Meaning |
|---|---|
| `content`, `cf`, `mf`, `popularity`, `geo`, `price`, `cuisine`, `rating` | the blend's normalised components: content similarity, item-KNN, ALS, popularity, distance decay, price / cuisine compatibility, Bayesian rating |
| `content_raw`, `cf_raw`, `mf_raw`, `popularity_raw` | raw scores: per-pool min-max hides how confident a model is overall |
| `n_sources` | how many candidate sources nominated the item |
| `stars_train`, `log_reviews_train` | rating and review count from **training** rows |
| `item_days_since_last` | days since the restaurant's last training interaction |
| `distance_km` | haversine from the user's home or location |
| `user_log_activity` | log(1 + the user's interactions) |
| `user_days_since_last` | interaction recency |

Missing scores stay NaN. LightGBM learns a split direction for missing values, which is the
explicit handling the ranker needs.

**Labels and queries.**
- The label is graded: 2 for a 5-star visit, 1 for a 4-star visit, 0 otherwise. This matches LightGBM's default label gain 2^label − 1, which is the DCG gain above.
- A query is one recommendation request: `qid` = one user in one window. Rows of a query are contiguous; `LambdaRankRanker` checks this.
- Queries without a positive are dropped from training and early stopping. They carry no LambdaRank gradient, and LightGBM scores their NDCG as 1, which would inflate the curve.

**Objective.** `lambdarank`. Each pair (i, j) with y_i > y_j gets a gradient scaled by
|ΔNDCG_ij|, the NDCG change if the two swapped places, so the model optimises the ranking
metric directly.

**Protocol.**
1. Validation users are split once, by user: A (70 %) and B (30 %).
2. On A: tune the blend's weights; train the ranker, with early stopping and a 6-point grid (num_leaves 15/31/63 × min_child_samples 20/50) on an inner 20 % of A.
3. On B: choose the final model. Neither the blend nor the ranker has seen B's labels.
4. On test: score every model once.

## 5. Results (synthetic) and final model selection

Selection, on validation B (229 users), by NDCG@10:

| Model | NDCG@10 | Recall@10 |
|---|---|---|
| **hybrid_tuned** | **0.260** | 0.451 |
| hybrid_default | 0.255 | 0.433 |
| only_mf | 0.248 | 0.424 |
| lambdarank | 0.242 | 0.429 |
| only_cf | 0.206 | 0.393 |
| only_content | 0.128 | 0.233 |
| only_popularity | 0.107 | 0.187 |

**Final model: `hybrid_tuned`**, the weighted blend with weights tuned on validation:
content 0.17, CF 0.17, MF 0.40, popularity 0.09, geo 0.17.

Test (332 users), reported after the choice:

| Model | NDCG@10 | Gain vs MF-only (95 % CI) | Coverage | Head slots | Exposure Gini |
|---|---|---|---|---|---|
| lambdarank | 0.192 | +0.013 [−0.011, 0.036] | 0.73 | 0.54 | 0.59 |
| hybrid_tuned | 0.186 | +0.007 [−0.014, 0.027] | 0.75 | 0.49 | 0.56 |
| hybrid_default | 0.181 | +0.002 [−0.021, 0.025] | 0.78 | 0.49 | 0.57 |
| only_mf | 0.179 | — | 0.71 | 0.44 | 0.52 |
| only_popularity | 0.070 | −0.109 [−0.143, −0.074] | 0.09 | 0.84 | 0.94 |

What this does and does not show:
- **The ranker isn't the clear winner it looks like on test.** It scored highest there, but it ranked fourth on validation B, and its test gain over the tuned blend (+0.006, CI [−0.015, 0.028]) is not significant. Choosing it because of the test table would be selecting on test.
- **The hybrid, the ranker and MF-only are within noise of each other.** On this data the second stage adds no measurable value. Content-only, CF-only and popularity-only are significantly worse.
- **The ranker stopped early.** It used 16 trees, with 533 training queries. With so little data it overfits fast, and it leans on the MF score (40 % of gain from `mf` + `mf_raw`). Learning to rank usually needs far more queries than a 1500-user world provides. The real Yelp data should be the deciding test.
- **Popularity bias rises.** Every blend and the ranker push more popular places than MF alone (head slots 0.49–0.54 vs 0.44). It's measured here so it can be watched.

## 6. Experiment tracking (MLflow)

Each model in the study is one MLflow run in experiment `hungrezy-ranking`:

| Field | Where it is stored |
|---|---|
| Model name | run name + tag `model_name` |
| Dataset version | tag and param `dataset_version`: fingerprint of the cleaning report, or of the synthetic world's parameters |
| Hyperparameters | params; nested config flattened |
| Training configuration | `config.json` artifact: model config, split, user counts, k |
| Metrics | `val_*` (validation B) and `test_*` |
| Model artifacts | `lambdarank_model.txt` (LightGBM booster), `feature_importance.csv` |
| Timestamps | MLflow start / end time + tag `started_at` |
| Code version | tag `git_commit` |

Exactly one run is tagged `selected=true`.

MLflow 3 deprecated the plain file store, so runs go to a SQLite file
(`reports/mlflow/mlflow.db`, artifacts beside it). Set `MLFLOW_TRACKING_URI` to use a
server. `mlflow-skinny` + SQLAlchemy + Alembic form the optional `tracking` dependency group.
The serving image does not install them.
