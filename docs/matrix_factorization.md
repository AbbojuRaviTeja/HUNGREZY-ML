# Matrix factorisation in HUNGREZY

Code: `src/hungrezy_ml/recsys/mf.py`, `recsys/embeddings.py`, `evaluation/mf_study.py`.
Tests: `tests/test_mf_phase6.py`, `tests/test_recsys_phase6.py`.

## 1. Explicit and implicit models are different problems

| | Explicit-rating models | Implicit-feedback models |
|---|---|---|
| Input | Star ratings 1–5 | Did the user engage: positive reviews, tips, saves, clicks |
| What a missing cell means | Unknown. It is left out of the loss | "Probably not interested", held only weakly |
| Output | A predicted rating | A ranking of restaurants |
| Metric | RMSE, MAE on held-out ratings | NDCG, recall, precision, AUC |
| Classes | `MatrixFactorization`, `BiasedMFRecommender`, `SVDRatingModel` | `PureSVDRecommender`, `ALSRecommender`, `BPRRecommender`, `ImplicitLibRecommender` |

Never treat a missing rating as a 0-star rating:
- Explicit models fit only the observed entries.
- Implicit models do use unobserved pairs, but with the lowest confidence (ALS), or only as sampled "less preferred than a positive" examples (BPR).

A low rating is not a positive. Implicit models receive `positive_feedback(R)`, which keeps only ratings of 4 and above.

## 2. The model R ≈ U Vᵀ

R is the U × I user–restaurant matrix. We look for U (U × k) and V (I × k) with k ≪ min(U, I), and predict

    r̂_ui = U_u · V_i = Σ_f U_uf V_if

- **Latent factors.** Each of the k dimensions is a direction of taste learned from behaviour alone, for example "late-night, cheap", "spicy" or "upscale". Nothing assigns them a meaning, and they are not unique. Any rotation (U R, V R) with R orthogonal gives identical predictions, so only the geometry between vectors is meaningful.
- **Embeddings.** The row U_u is the user's embedding and V_i the restaurant's. Two restaurants with nearby vectors (cosine) are liked by the same people. This powers "similar restaurants" (`similar_items`). The study checks whether embedding neighbours share a cuisine more often than random pairs do (`neighbour_tag_agreement`). Cuisines are never shown to the models, so a lift above 1 means they learned it from behaviour.
- **Why low rank works.** Tastes are correlated. Thousands of restaurants are explained by a few dozen underlying preferences, so a k-dimensional summary generalises to pairs that were never observed.

## 3. Loss, regularisation, gradient descent (Part B)

The objective, exactly as implemented (`MatrixFactorization`, `reg_mode="frobenius"`), where Ω is the set of observed ratings:

    L = Σ_{(u,i)∈Ω} (r_ui − U_u·V_i)² + λ (‖U‖_F² + ‖V‖_F²)

- **Loss function.** The squared error on observed ratings is the negative log-likelihood under Gaussian rating noise. Minimising it targets RMSE.
- **Regularisation.** λ‖·‖² is a Gaussian prior on the factors (MAP estimation). Without it, a user with 2 ratings gets factors that fit those 2 numbers exactly and say nothing true about the next restaurant. λ trades fit for simplicity. It is chosen on the validation window, never on test.
- **Gradient.** With e_ui = r_ui − r̂_ui:

      ∂L/∂U_u = −2 Σ_{i∈Ω_u} e_ui V_i + 2λ U_u
      ∂L/∂V_i = −2 Σ_{u∈Ω_i} e_ui U_u + 2λ V_i

- **Gradient descent.** The update is θ ← θ − η ∂L/∂θ. We use mini-batch *stochastic* gradient descent and write L as one term per observed rating:

      ℓ_ui = e_ui² + λ (‖U_u‖²/n_u + ‖V_i‖²/n_i)

  These terms sum to L exactly, because each of a user's n_u terms carries 1/n_u of their penalty. The per-term step (the factor 2 folded into η) is:

      U_u += η (e_ui V_i − λ U_u / n_u),   V_i += η (e_ui U_u − λ V_i / n_i)

  When the batch is all ratings, one epoch is exactly one full gradient step. A finite-difference test checks this: `test_full_batch_epoch_is_exact_gradient_descent`.
- **Weighted-λ variant.** `reg_mode="weighted"` drops the 1/n division, giving the penalty λ Σ_u n_u‖U_u‖². This is the penalty that Funk/Koren-style SGD and ALS-WR (Zhou et al. 2008) actually use, and it taxes heavy users more. `BiasedMFRecommender` uses it.
- **Biases.** `biased=True` predicts r̂ = μ + b_u + b_i + U_u·V_i. Then the factors only model the interaction, not "this user rates everything high". The plain model has no μ and needs one extra factor to carry the mean; a test demonstrates this.
- **Learning rate η.** Too large and the updates overshoot, so the loss grows. Divergence raises `FloatingPointError`. Too small and training crawls. η and λ interact: the effective shrinkage per step is η λ.
- **Overfitting.** Training error keeps falling while validation error turns up. The study's `mf_plain_no_reg` run (λ = 0) shows the textbook shape in `curves.png`. `test_no_regularisation_overfits` pins it down on synthetic data.
- **Early stopping.** After each epoch we compute validation RMSE on a later time window. We keep the best epoch's parameters, stop after `patience` epochs without improvement, and restore the best.
  - `min_epochs` delays this. The factors start near 0, which is a saddle point of U·V, so early epochs can be a plateau.
  - We saw this on the synthetic world. Biased MF's validation error *rose* for about 20 epochs while only the biases learned, then fell well below its epoch-1 value. With patience 5 and no warm-up it stopped at epoch 1.

## 4. SVD (Part C)

Any real matrix factors as A = U Σ Vᵀ:
- **Singular vectors.** U and V have orthonormal columns: the left singular vectors (user side) and the right ones (item side).
- **Singular values.** σ₁ ≥ σ₂ ≥ … ≥ 0 measure how much of A each direction explains. ‖A‖_F² = Σ σ².
- **Low-rank approximation.** By Eckart–Young, keeping the top k terms gives the best rank-k approximation in Frobenius norm, with error √(Σ_{j>k} σ_j²). `test_sparse_plus_low_rank_operator` checks that identity.
- **Dimensionality reduction.** A user's row of length I becomes k numbers, the coordinates in the top-k item directions.

Plain SVD needs every cell filled, and a ratings matrix is more than 99 % missing. How the gaps are filled is a modelling assumption:

1. **Baseline imputation** (`SVDRatingModel`, `impute_iters=0`).
   - Fit b_ui = μ + b_u + b_i by ridge regression; `baseline_biases` uses exact coordinate steps.
   - Take the residuals z_ui = r_ui − b_ui on observed cells and 0 elsewhere. That means "missing = what the baseline predicts".
   - Run a truncated SVD of Z and predict b_ui + (U_k Σ_k V_kᵀ)_ui.
   - Rank k is chosen on validation (the "SVD rank sweep" in the report).
2. **Hard-impute (EM).** The imputed zeros still pull the fit toward the baseline. Refill the missing cells with the current estimate L and repeat:

       X = P_Ω(Z) + P_Ω⊥(L) = P_Ω(Z − L) + L      (sparse + low rank)

   Each step cannot increase the error on observed entries; a test checks this. X is never formed: `SparsePlusLowRank` gives the randomised SVD X @ M and Xᵀ @ M in O(nnz·k).
3. **Soft-impute** (Mazumder, Hastie, Tibshirani 2010) adds shrinkage σ → max(σ − s, 0). That is the nuclear-norm penalty, SVD's form of regularisation.

**SVD compared with gradient-descent MF.**
- SVD solves its (imputed) problem exactly and fast, with no learning rate and no epochs.
- But it fits the imputed values as if they were data. MF fits observed ratings only and regularises each factor, which is the right model for missing-not-at-random data.
- PureSVD for ranking is a different case. There, missing = 0 *is* the implicit-feedback assumption, and it is a strong top-N baseline (Cremonesi et al. 2010).

## 5. ALS for implicit feedback (Part D)

    min_{X,Y} Σ_{u,i} c_ui (p_ui − x_uᵀ y_i)² + λ (‖X‖_F² + ‖Y‖_F²)

- **p_ui** = 1 if the user engaged with the restaurant, else 0: the *preference*.
- **c_ui** = 1 + α r_ui: the *confidence*. r is the engagement strength (reviews, tips, saves, with recency decay; `recsys/signals.py`).
- The sum runs over **all** pairs. Unobserved pairs pull scores toward 0 with weight 1, observed ones toward 1 with weight 1 + α r.
- With Y fixed, each x_u is a ridge regression with a closed-form solution:

      x_u = (YᵀY + Yᵀ(C_u − I)Y + λI)⁻¹ YᵀC_u p_u

  YᵀY is shared. C_u − I is non-zero only on the user's n_u items, so each solve costs O(k² n_u + k³) rather than O(k² I). Then swap roles for Y. Each half-step minimises L exactly, so the loss never increases; a test checks this.

**The `implicit` library.**
- `ImplicitLibRecommender` wraps `implicit` 0.7. The library reads each stored value as c_ui itself, and its `alpha` only multiplies that value.
  - Before this phase the wrapper passed α straight through. The library therefore optimised c = α r, not 1 + α r, a different objective from the scratch model.
  - It now passes 1 + α r with the library's α = 1 (`implicit_confidence`).
- With the exact solver (`use_cg=False`), one library iteration equals our scratch iteration to about 1e-15 from the same starting factors (`test_implicit_library_exact_step_equals_scratch_als`).
- The default conjugate-gradient solver (`use_cg=True`) takes a few approximate steps per row. It is much faster at scale and slightly inexact.

## 6. BPR (Part E)

    L_BPR = −Σ_{(u,i,j)} ln σ(x̂_ui − x̂_uj) + λ‖Θ‖²,   x̂_ui = x_uᵀ y_i + b_i

- **Positive interactions.** These are the (u, i) pairs the user engaged with.
- **Sampled negatives.** j is drawn uniformly from the restaurants u has *not* interacted with. Rejection sampling guarantees that a known positive is never used as a negative.
  - j is not assumed to be disliked. The model only assumes u prefers i *to* j, which is much weaker and more defensible than "missing = 0".
- **Pairwise preference learning.** The model learns orderings, not values. ln σ(x̂_ui − x̂_uj) is a smooth stand-in for AUC, the probability that a random positive outranks a random negative.
- **Ranking-oriented optimisation.** ALS regresses toward 0/1 targets. BPR optimises the order directly, which is what a top-10 list needs. It is trained by SGD on sampled triples, with g = σ(−x̂_uij):

      x_u += η (g (y_i − y_j) − λ x_u),   y_i += η (g x_u − λ y_i),   y_j += η (−g x_u − λ y_j)

**Learning curves for implicit models.** `SampledAUC` scores each held-out positive against a *fixed* set of 50 sampled negatives, so values from different epochs are comparable. BPR uses it for early stopping, restoring the best epoch. Uniform negatives make sampled AUC an easy metric, so final comparisons use full-catalogue NDCG and recall on the test window instead.

## 7. Running the comparison

    uv run python -m hungrezy_ml.evaluation.mf_study --sample 50000   # real data, once processed
    uv run python -m hungrezy_ml.evaluation.mf_study --synthetic      # generated demo world

The data is split chronologically into train, validation and test. Everything is chosen on validation: λ for each MF variant, the SVD rank, and the early-stopping epoch. The test window is scored once.

Output goes to `reports/mf_study.<suffix>/`:
- `report.md`
- separate tables for explicit and implicit models
- `curves.png` and `curves.csv`
- user and restaurant embeddings in `embeddings/`, keyed by `user_id` and `business_id`

Reports are generated and never committed.

**Status.** Every number so far comes from the synthetic world, which exists to exercise the code. There are no Yelp results until the raw files are in `$HUNGREZY_DATA_DIR/raw/` and the pipeline has run.

## References

- Koren, Bell, Volinsky (2009). Matrix factorization techniques for recommender systems.
- Hu, Koren, Volinsky (2008). Collaborative filtering for implicit feedback datasets.
- Rendle, Freudenthaler, Gantner, Schmidt-Thieme (2009). BPR: Bayesian personalized ranking from implicit feedback.
- Zhou, Wilkinson, Schreiber, Pan (2008). Large-scale parallel collaborative filtering for the Netflix Prize (ALS-WR).
- Mazumder, Hastie, Tibshirani (2010). Spectral regularization algorithms for learning large incomplete matrices.
- Halko, Martinsson, Tropp (2011). Finding structure with randomness.
- Cremonesi, Koren, Turrin (2010). Performance of recommender algorithms on top-N recommendation tasks.
