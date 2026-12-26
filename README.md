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

## Phase status

| Phase | Status |
|---|---|
| 1. Python and ML environment | In progress |
| 2–9 | Not started |
