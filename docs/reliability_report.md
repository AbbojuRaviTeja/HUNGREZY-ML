# ML service reliability report (release candidate 1.0.0rc1)

Measured on 2026-12-30.
- **Machine:** Intel Core (family 6, model 140), 4 cores / 8 threads, 8 GB RAM, Windows 11, Python 3.12.0.
- **Data:** every result below comes from synthetic data. **No real Yelp data has been processed yet** (`D:\HUNGREZY-data\processed` is empty), so this report says nothing about model accuracy or latency at full Yelp scale. Those need their own run once the data pipeline has run.

## 1. Test suite

`uv run pytest` gives **520 passed, 1 skipped**. The skipped test checks the real processed tables and runs automatically once they exist.

| Layer | Where | What is checked |
|---|---|---|
| Unit: algorithms | `test_recsys_phase*.py`, `test_mf_*`, `test_knn_extended.py`, `test_implicit.py`, `test_hybrid_engine.py`, `test_ranking_eval.py` | popularity, content (TF-IDF, cosine), item and user KNN, SVD, gradient-descent MF, ALS, BPR, hybrid blend, normalisation (min-max, percentile, rank, constant and missing scores), Haversine and distance decay, MMR, cold start, LambdaRank, metrics |
| Unit: features and loading | `test_ranking_eval.py`, `test_service_api.py` | the ranking feature store and its leakage guard; the model registry (pinned version, newest-valid fallback, corrupt hash, incompatible format or library, failed validation, missing directory); hot reload |
| Data | `test_clean.py`, `test_data_quality.py`, `test_quality_and_export.py` | schema, nulls, duplicate ids and pairs, ids consistent across tables, rating range 1–5, coordinate, stars, price and review-count ranges, NaN and infinity in data and model arrays; legitimately missing values (unknown price) are accepted |
| API | `test_service_api.py` (TestClient), `test_api_integration.py` (a real uvicorn process plus HTTPX) | valid, invalid (18 malformed bodies) and missing fields, malformed JSON, unknown users (cold-start fallback), unknown restaurant and cuisine (404), empty results, model unavailable (503), cache store down (still serves), auth (401), rate limit (429 plus Retry-After), timeout (504), generic 500 with no internal detail, request-id propagation, no personal data in logs, OpenAPI drift |
| ML behaviour | `test_ml_behaviour.py` | 240 randomised requests across the four modes with random location, radius, price, exclusions, closed restaurants, hour and diversity. On every response: scores finite, no duplicate ids, ranks 1..n, ordered by score, exclusions and already-visited restaurants never returned, closed, price and radius filters respected, features within [0, 1]. Also: fallback for new users, metadata-only restaurants recommended, batch results equal to single results |
| Reproducibility | `test_reproducibility.py`, `test_ml_behaviour.py`, `test_quality_and_export.py` | fixed seeds; same data and seed give identical factors and identical recommendations; the dataset fingerprint depends on content, not row or column order; versioned artifacts round-trip with seed, fingerprint and library versions; the preprocessing pipeline is repeatable |

**"Database unavailable".** The ML service has no database. Its only external store is the optional Redis response cache. The test for this case takes the cache store down. The service still answers 200, counts the cache errors, and treats every lookup as a miss. Backend database outages belong to HUNGREZY-B, which already falls back to popularity when the ML service is down.

**Redis.** The Redis backend is tested against an in-memory fake client, because no Redis server was available on this machine. The `redis` client library is real; the fake only replaces the network.

## 2. Coverage

`uv run pytest --cov=hungrezy_ml` gives **94% line coverage** (6672 statements, 369 not covered). CI now fails below 90%. The HTML report is written to `reports/coverage/`, which is not committed.

| Area | Coverage |
|---|---|
| service API, core (auth, middleware, logging, security), schemas, monitoring | 100% |
| service pipeline / engine / cache | 95% / 95% / 90% |
| model registry: selection / bundle / validation | 95% / 84% / 89% |
| recsys algorithms | 97–100% |
| data pipeline and validation | 92–100% |
| offline studies (`evaluation/*_study.py`, CLIs) | 71–94% |

The lines that are not covered are mostly CLI argument handling and logging in the offline study scripts, and Redis connection setup (`RedisCache.from_url`).

## 3. API reliability

Every failure mode returns a deliberate status with one JSON error shape and a request id:

| Failure | Behaviour verified |
|---|---|
| Invalid input | 422 naming the field and the reason; the submitted value is not echoed |
| Unknown user | no error: onboarding, sparse-history or popularity fallback, and `strategy` says which |
| Unknown restaurant or cuisine | 404 `unknown_restaurant` / `unknown_cuisine` |
| A mode that cannot score this user | 200, empty list, `strategy: "unavailable"`; another model is never quietly substituted |
| Filters exclude everything | 200, empty list, the real strategy |
| No valid model on disk | the process starts; `/health` 200, `/ready` false, recommendations 503 |
| Corrupt or incompatible newest model | rejected with a reason; the previous valid version serves |
| Cache store down | still serves (slower); errors counted in `/models/status` |
| Slow request | 504 after `HUNGREZY_REQUEST_TIMEOUT_S` |
| Bug | 500 `internal_error`; the details go only to the log |
| Missing or wrong token | 401; `/health`, `/ready` and `/metrics` stay open for probes |
| Burst over the limit | 429 with `Retry-After` |

## 4. Performance benchmark

`uv run --group load python scripts/benchmark.py` builds a synthetic bundle (5000 users, 3000 restaurants, 100,000 interactions; build time 9.4 s). It starts the real service (one uvicorn worker, `OPENBLAS_NUM_THREADS=1`) and drives it with Locust on the same machine. Locust also uses CPU there, so the server numbers are slightly pessimistic.

Traffic mix: personalized 5, hybrid with location, radius, price and hour 3, new-user onboarding 2, similar 1, explain 1.

| Scenario | Users | Req/s | P50 ms | P95 ms | P99 ms | Errors | RSS idle → peak | Cache hit rate |
|---|---|---|---|---|---|---|---|---|
| One user, cache off (latency of a single request) | 1 | 23.3 | 11 | 17 | 19 | 0 / 699 | 194 → 196 MB | off |
| Saturated, cache off (every request unique) | 20 | 91.6 | 180 | 310 | 390 | 0 / 5505 | 193 → 205 MB | off |
| Saturated, 60% repeated requests, cache on (TTL 60 s) | 20 | 208.2 | 58 | 150 | 200 | 0 / 12515 | 194 → 214 MB | 74.9% |

Per endpoint, for one user with the cache off, P50 / P95 in ms:
- similar: 8 / 11
- new user: 10 / 15
- explain: 11 / 15
- personalized: 11 / 16
- hybrid with filters: 13 / 18

Model load takes 0.2–0.5 s and warm-up 0.02–0.03 s.

Interpretation:
- One request costs about 11 ms of CPU. The saturated throughput with the cache off (92 req/s, roughly 1 ÷ 11 ms) shows that one worker runs requests effectively one at a time: the numpy work is CPU-bound and holds the GIL between BLAS calls.
- Under 20 concurrent users, the latency above that 11 ms is queueing, not slower scoring. Throughput scales with uvicorn workers or replicas, not with more threads.
- The cache more than doubles throughput for repeated traffic. The 75% hit rate is higher than the 60% share of deliberately repeated requests, because known-user personalized requests also repeat naturally.

**Targets** for this synthetic scale, set after the baseline with headroom. They are a regression gate, not a capacity promise:

| Metric | Target | Measured |
|---|---|---|
| Single-request P95 / P99 | ≤ 30 ms / ≤ 50 ms | 17 / 19 ms |
| Saturated throughput per worker, cache off | ≥ 75 req/s | 91.6 |
| Saturated P99 per worker, 20 users, cache off | ≤ 600 ms (backend `ML_TIMEOUT_MS` is 800 ms) | 390 ms |
| Error rate under load | 0% | 0% |
| Peak RSS per worker | ≤ 300 MB | 214 MB |
| Cache hit rate | no fixed target: it depends on real traffic; watch the `hungrezy_cache_requests_total` metric | 74.9% on the mixed profile |

Scoring is O(restaurants × factors) per request. At Yelp scale (roughly 50k restaurants after filtering) both latency and memory will be higher, and the targets have to be re-set from a run on that bundle.

## 5. Defects found and fixed

| # | Defect | Effect | Fix |
|---|---|---|---|
| 1 | Bundles recorded no dataset fingerprint: neither the bundle CLI nor retraining passed one | A served model could not be traced to the data that trained it | `build_bundle` computes a content hash of the training frames by default (`data_fingerprint`); tested for order independence and for detecting changes |
| 2 | The package major version was compared as text (`"10" > "9"` is False) | A bundle from a newer major version could have been accepted | Numeric comparison, with a regression test |
| 3 | `Settings(...)` built directly defaulted to 600 requests/min in every environment, while `from_env` disabled it outside production | Inconsistent behaviour; random-request tests hit 429 | The default depends on the environment in both paths; tested |
| 4 | Generic 500 responses had no `X-Request-ID` (Starlette runs that handler outside the middleware) | 500s could not be correlated with logs | The handler sets the header; tested |
| 5 | A filtered-out result was reported as `strategy: "unavailable"` | Callers could not tell "no matches" from "model cannot score" | Different strategies for the two cases; tested |
| 6 | uvicorn's own access log records concrete paths such as `/users/<id>/...` | User ids in logs | The image runs with `--no-access-log`; the service's own access log records route templates only |
| 7 | After the image switched to `HUNGREZY_ENV=production`, the CI Docker smoke test would have started a container with no token | CI failure | CI passes a test token and also checks that auth is enforced (401 without, 200 with) |
| 8 | The benchmark measured the Windows venv launcher process (7.5 MB) instead of the interpreter | Wrong memory numbers (tooling) | RSS is summed over the process tree |

No defect is known to be open. Known limitations, not defects:
- There are no real-data results.
- Redis is tested with a fake client only.
- A timeout returns 504, but the computation still finishes in its thread, because Python cannot cancel a running thread.

## 6. Release candidate

The package is versioned `1.0.0rc1`. The release gate is the CI workflow:
- ruff lint and format;
- the full test suite with coverage of at least 90%;
- the OpenAPI drift test;
- a Docker build plus a smoke test of a container that starts without a model and enforces the token.

What remains before 1.0.0:
- run the data pipeline and the model studies on the real Yelp data;
- re-run this benchmark on the real bundle and re-set the targets;
- optionally, run the cache tests against a live Redis server.
