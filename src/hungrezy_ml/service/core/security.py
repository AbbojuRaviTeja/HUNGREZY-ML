"""Internal service authentication: a shared secret between HUNGREZY-B and this service.

The caller sends `Authorization: Bearer <token>` (or `X-Service-Token: <token>`). The
token is compared in constant time (hmac.compare_digest), so response timing does not leak
how much of a guess was right. Liveness, readiness and metrics stay open so orchestrators
and Prometheus can reach them without the secret. With no token configured, auth is off
(development only: production refuses to start without one, see core/config.py).

The ML service is meant to sit on a private network behind the backend; the token is a
second line of defence, not a replacement for network isolation.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request

OPEN_PATHS = frozenset({"/health", "/ready", "/metrics"})


def presented_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return request.headers.get("x-service-token") or None


def check(request: Request, expected: str | None) -> None:
    """Raise 401 unless the request carries the expected token (no-op when auth is off)."""
    if not expected or request.url.path in OPEN_PATHS:
        return
    got = presented_token(request)
    if got is None or not hmac.compare_digest(got.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid service token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def caller_id(request: Request) -> str:
    """Who to rate-limit: authenticated callers share one identity per token; otherwise the
    client address. The token itself is never used as a key (it would end up in memory
    dumps and Redis): only a short hash."""
    token = presented_token(request)
    if token:
        import hashlib

        return "tok:" + hashlib.sha256(token.encode()).hexdigest()[:12]
    return "ip:" + (request.client.host if request.client else "unknown")
