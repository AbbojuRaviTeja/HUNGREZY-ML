# HUNGREZY-ML

The machine-learning side of **HUNGREZY**, a restaurant recommendation platform. This repo
holds the data pipeline (Yelp Open Dataset), the recommendation models, offline evaluation,
and (from Phase 9) the FastAPI inference service. The main NestJS backend is in the
sibling repo `HUNGREZY-B`.

## Requirements

- Python 3.12 (uv picks it up from `.python-version`)
- [uv](https://docs.astral.sh/uv/) 0.14 or newer

## Setup

```bash
uv sync                      # creates .venv and installs exactly what uv.lock specifies
uv run pre-commit install    # lint and strip notebook outputs on every commit
```

## Data

The Yelp Open Dataset must be downloaded manually from https://www.yelp.com/dataset
(you have to accept its terms; it may not be redistributed or committed).

1. `cp .env.example .env` and set `HUNGREZY_DATA_DIR` to a drive with at least 15 GB free.
2. Extract the five `yelp_academic_dataset_*.json` files into `$HUNGREZY_DATA_DIR/raw/`.
3. Convert them to typed Parquet:

```bash
uv run python -m hungrezy_ml.data.ingest --check              # which files are present
uv run python -m hungrezy_ml.data.ingest --limit 10000        # quick sample files
uv run python -m hungrezy_ml.data.ingest                      # full conversion
```

Each output `interim/<entity>.parquet` comes with a `<entity>.manifest.json` listing the
source size, row counts, rejected rows and timing. Load data with
`hungrezy_ml.data.loaders.load_entity(...)`, and always pass `columns=` for `review`.

4. Clean, validate and build the processed datasets:

```bash
uv run python -m hungrezy_ml.data.pipeline --sample 10000   # on the sample files
uv run python -m hungrezy_ml.data.pipeline                  # full run
```

This writes `processed/` with `restaurants`, `users`, `reviews`, `interactions` (explicit
feedback), `tips`, `implicit_events` (implicit feedback) and `checkins` (restaurant-level
visits) as Parquet, plus `restaurants_catalog.jsonl` for the backend import,
`cleaning_report.json`, and `quality_report.json` / `quality_report.md` (column profiles,
null rates, density, activity distributions). Every table passes a Pandera contract and
cross-table referential-integrity checks before anything is written.
See [docs/data_dictionary.md](docs/data_dictionary.md) for every column and transformation.

## Models, retraining and the service

```bash
uv run python -m hungrezy_ml.evaluation.run                 # offline comparison of all models
uv run python -m hungrezy_ml.evaluation.cf_study            # KNN variants vs content-based (--synthetic for a demo)
uv run python -m hungrezy_ml.evaluation.mf_study            # MF / SVD / ALS / BPR comparison, curves, embeddings
uv run python -m hungrezy_ml.evaluation.hybrid_study        # hybrid weights, normalisation, distance decay, MMR, cold start
uv run python -m hungrezy_ml.evaluation.ranking_study       # LambdaRank vs the blend, model selection, MLflow runs
uv run python -m hungrezy_ml.nlp.sentiment                  # review aspect sentiment (optional)
uv run python -m hungrezy_ml.service.bundle --signals       # train and save a serving bundle
uv run python -m hungrezy_ml.pipeline.retrain               # retrain + promotion gate
uv run uvicorn hungrezy_ml.service.app:app --port 8000      # serve (Swagger at /docs)
```

App activity from the backend (`npm run export:interactions` in HUNGREZY-B) is imported with
`uv run python -m hungrezy_ml.data.app_events <export.jsonl>`. It is appended to
`processed/app_events.parquet` and deduplicated on the event id.

Retraining tunes ALS on the validation window. It tries both "positive ratings only" and
"ratings + tips + app events" (see `recsys/signals.py`) and keeps whichever ranks better.
It then retrains the current production config on the same split and promotes the new model
only if its test NDCG@k is not worse beyond the tolerance and the sanity checks pass. Every
decision is logged to `reports/retrain/`.

Service endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /v1/recommendations` | Recommendations for a backend profile (HUNGREZY-B contract) |
| `GET /v1/restaurants/{id}/similar` | Similar restaurants (contract) |
| `POST /v1/restaurants/{id}/explanation` | Why a restaurant suits a backend profile |
| `GET /users/{id}/recommendations` | Recommendations for a known user; `lat`/`lon`, `hour`, `diversity` filters |
| `GET /users/{id}/recommendations/{bid}/explanation` | Exact "because you liked X" contributions plus other reasons |
| `GET /search?q=` | Free-text semantic search (LSA) |
| `GET /metrics` | Prometheus metrics |

## Common commands

```bash
uv run pytest                # run the tests
uv run ruff check .          # lint
uv run ruff format .         # format
uv run jupyter lab           # notebooks
```

## Layout

```
src/hungrezy_ml/   library code (imported by notebooks, scripts and the API)
tests/             pytest tests
notebooks/         exploration only; reusable logic moves into src/
data/raw/          Yelp JSON, never modified and never committed
data/interim/      intermediate outputs
data/processed/    cleaned, validated datasets
models/            trained model artifacts (not committed)
reports/figures/   generated plots
```

## Status

"Tested" means covered by automated tests on synthetic data. **Nothing has been run on
the real Yelp data yet**, so there are no real accuracy numbers.

| Area | Status |
|---|---|
| Environment, ingest, cleaning, validation, data dictionary | Tested |
| EDA report | Tested; not yet run on real data |
| Baselines, content-based, KNN, matrix factorisation, ALS, BPR | Tested |
| Gradient-descent MF with early stopping, SVD imputation, embedding export | Tested; math in `docs/matrix_factorization.md` |
| Hybrid engine: candidate generation, normalisation, tuned weighted blend, distance decay, MMR, cold start | Tested; math and synthetic results in `docs/hybrid_engine.md` |
| Learning to rank (LightGBM LambdaRank), model selection, MLflow tracking | Tested; protocol and synthetic results in `docs/evaluation.md` |
| Offline evaluation (global and per-user temporal splits, graded ranking metrics, coverage, popularity bias, RMSE/MAE, bootstrap) | Tested |
| FastAPI service, model bundles, Docker image, CI | Tested; CI green |
| Prometheus metrics, gated retraining | Tested |
| Tips, check-ins and app events as model signals | Tested |
| Review aspect sentiment, semantic search, explanations | Tested; no PyTorch models yet |
| Sentence-transformer embeddings | Not started (needs PyTorch, about 2-3 GB) |
| Real-data results | Blocked until the Yelp files are in `$HUNGREZY_DATA_DIR/raw/` |
