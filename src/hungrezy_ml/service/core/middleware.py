"""The request pipeline every call goes through, outermost first:

    request id  -> taken from X-Request-ID when it is a safe token, else generated; echoed
                   back and attached to every log line and error body
    auth        -> core/security.py (401)
    rate limit  -> core/rate_limit.py (429 + Retry-After)
    timeout     -> 504 after HUNGREZY_REQUEST_TIMEOUT_S
    access log  -> core/logging.py, one structured line; Prometheus counters / histograms

Timeouts and sync handlers: model endpoints are plain `def` functions, which FastAPI runs
in its worker thread pool (the work is CPU-bound numpy / scipy; an `async def` would block
the event loop). A thread cannot be killed, so on timeout the CLIENT gets a 504 at the
deadline and the thread finishes in the background; its result is discarded. The deadline
bounds the caller's wait (the backend's client timeout is shorter still and falls back to
popularity), and the rate limiter bounds how much abandoned work can pile up.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from hungrezy_ml.service.core import security
from hungrezy_ml.service.core.config import Settings
from hungrezy_ml.service.core.errors import _body
from hungrezy_ml.service.core.rate_limit import TokenBucketLimiter

log = logging.getLogger("hungrezy.service.access")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
UNLIMITED_PATHS = frozenset({"/health", "/ready", "/metrics"})


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def install(app: FastAPI, settings: Settings) -> TokenBucketLimiter:
    limiter = TokenBucketLimiter(settings.rate_limit_per_min, settings.rate_limit_burst)
    app.state.limiter = limiter

    @app.middleware("http")
    async def pipeline(request: Request, call_next):
        start = time.perf_counter()
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _SAFE_ID.match(incoming) else uuid.uuid4().hex
        request.state.request_id = rid
        status = 500
        try:
            try:
                security.check(request, settings.service_token)
                if request.url.path not in UNLIMITED_PATHS:
                    wait = limiter.acquire(security.caller_id(request))
                    if wait > 0:
                        raise HTTPException(
                            status_code=429,
                            detail="rate limit exceeded",
                            headers={"Retry-After": limiter.retry_after(wait)},
                        )
            except HTTPException as e:
                code = "unauthorized" if e.status_code == 401 else "rate_limited"
                response = JSONResponse(
                    _body(request, code, str(e.detail)),
                    status_code=e.status_code,
                    headers=e.headers,
                )
            else:
                try:
                    response = await asyncio.wait_for(
                        call_next(request), timeout=settings.request_timeout_s
                    )
                except TimeoutError:
                    response = JSONResponse(
                        _body(request, "timeout", "request timed out"), status_code=504
                    )
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            elapsed = time.perf_counter() - start
            template = _route_template(request)
            m = getattr(app.state, "metrics", None)
            if m is not None and template != "/metrics":
                m.observe(request.method, template, status, elapsed)
            engine = getattr(app.state, "engine", None)
            log.info(
                "request",
                extra={
                    "request_id": rid,
                    "method": request.method,
                    "route": template,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 2),
                    "model_version": engine.version if engine is not None else None,
                },
            )

    return limiter
