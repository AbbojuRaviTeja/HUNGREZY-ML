"""Prometheus metrics for the ML service, served at GET /metrics.

Labels use the route TEMPLATE (e.g. /v1/restaurants/{business_id}/similar), never the raw
path: raw paths carry ids, which would create a new time series per restaurant
(unbounded cardinality) and eventually overwhelm Prometheus.

Each app gets its own CollectorRegistry, so tests (and multiple apps in one process)
never collide on the global default registry. Requests are observed by the request
middleware (core/middleware.py), so 401 / 429 / 504 answers are counted too.
"""

from __future__ import annotations

from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class ServiceMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "hungrezy_http_requests_total",
            "HTTP requests",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "hungrezy_http_request_duration_seconds",
            "Request latency",
            ["method", "route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.recommended = Counter(
            "hungrezy_recommendations_served_total",
            "Items returned by recommendation routes",
            ["strategy"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "hungrezy_model_info",
            "Loaded model version (value is always 1)",
            ["version"],
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "hungrezy_model_loaded", "1 if a model is loaded", registry=self.registry
        )
        self.model_loads = Counter(
            "hungrezy_model_loads_total",
            "Model load attempts by outcome",
            ["outcome"],  # loaded | rejected | missing
            registry=self.registry,
        )
        self.cache = Counter(
            "hungrezy_cache_requests_total",
            "Response cache lookups",
            ["result"],  # hit | miss | error
            registry=self.registry,
        )
        self.stage = Histogram(
            "hungrezy_pipeline_stage_seconds",
            "Time per inference stage",
            ["stage"],  # features | filtering | candidates | ranking | formatting
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.warmup_seconds = Gauge(
            "hungrezy_model_warmup_seconds",
            "Time spent warming the loaded model up",
            registry=self.registry,
        )

    def set_model(self, version: str | None) -> None:
        self.model_info.clear()
        if version:
            self.model_info.labels(version=version).set(1)
        self.model_loaded.set(1 if version else 0)

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(method, route).observe(seconds)

    def cache_counts(self) -> dict[str, float]:
        return {r: self.cache.labels(r)._value.get() for r in ("hit", "miss", "error")}

    def cache_hit_rate(self) -> float | None:
        c = self.cache_counts()
        total = c["hit"] + c["miss"]
        return c["hit"] / total if total else None


def install(app: FastAPI) -> ServiceMetrics:
    m = ServiceMetrics()
    app.state.metrics = m

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    return m
