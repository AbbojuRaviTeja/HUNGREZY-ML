"""Service configuration, read from the environment once at startup.

    HUNGREZY_ENV                 development | test | production   (default development)
    HUNGREZY_MODEL_DIR           where versioned bundles live         (default <project>/models)
    HUNGREZY_MODEL_VERSION       pin a version; empty = newest compatible one
    HUNGREZY_SERVICE_TOKEN       shared secret for internal callers; empty = auth off
                                 (refused when HUNGREZY_ENV=production)
    HUNGREZY_RATE_LIMIT_PER_MIN  requests per minute per caller; 0 = off
                                 (default 600 in production, off otherwise)
    HUNGREZY_RATE_LIMIT_BURST    bucket size                              (default 60)
    HUNGREZY_REQUEST_TIMEOUT_S   answer 504 after this many seconds       (default 2.0)
    HUNGREZY_CACHE_TTL_S         response cache lifetime; 0 = off         (default 60)
    HUNGREZY_CACHE_MAX_ENTRIES   in-memory cache size                     (default 10000)
    HUNGREZY_REDIS_URL           use Redis for the cache instead of memory (shared by replicas)
    HUNGREZY_WARMUP              run warm-up requests after loading       (default true)
    HUNGREZY_LOG_LEVEL           INFO, WARNING, ...                       (default INFO)
    HUNGREZY_LOG_JSON            JSON log lines                           (default true)

Secrets come only from the environment and are never logged or returned.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(v: str | None, default: bool) -> bool:
    if v is None or v == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _num(env: dict, key: str, default: float, cast=float, minimum: float = 0.0):
    raw = env.get(key)
    if raw is None or raw == "":
        return cast(default)
    try:
        value = cast(raw)
    except ValueError as e:
        raise ValueError(f"{key} must be a number, got {raw!r}") from e
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class Settings:
    env: str = "development"
    model_dir: Path | None = None
    model_version: str | None = None
    service_token: str | None = field(default=None, repr=False)  # never in repr / logs
    rate_limit_per_min: float | None = None  # None: 600 in production, otherwise off
    rate_limit_burst: int = 60
    request_timeout_s: float = 2.0
    cache_ttl_s: float = 60.0
    cache_max_entries: int = 10_000
    redis_url: str | None = field(default=None, repr=False)  # may carry a password
    warmup: bool = True
    log_level: str = "INFO"
    log_json: bool = True

    def __post_init__(self) -> None:
        if self.env not in {"development", "test", "production"}:
            raise ValueError("HUNGREZY_ENV must be development, test or production")
        if self.env == "production" and not self.service_token:
            raise ValueError("HUNGREZY_SERVICE_TOKEN is required when HUNGREZY_ENV=production")
        if self.service_token is not None and len(self.service_token) < 16:
            raise ValueError("HUNGREZY_SERVICE_TOKEN must be at least 16 characters")
        if self.rate_limit_per_min is None:
            default = 600.0 if self.env == "production" else 0.0
            object.__setattr__(self, "rate_limit_per_min", default)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.service_token)

    @classmethod
    def from_env(cls, env: dict | None = None) -> Settings:
        e = dict(os.environ if env is None else env)
        model_dir = e.get("HUNGREZY_MODEL_DIR")
        return cls(
            env=e.get("HUNGREZY_ENV", "development") or "development",
            model_dir=Path(model_dir) if model_dir else None,
            model_version=e.get("HUNGREZY_MODEL_VERSION") or None,
            service_token=e.get("HUNGREZY_SERVICE_TOKEN") or None,
            rate_limit_per_min=_num(
                e,
                "HUNGREZY_RATE_LIMIT_PER_MIN",
                600.0 if e.get("HUNGREZY_ENV") == "production" else 0.0,
            ),
            rate_limit_burst=_num(e, "HUNGREZY_RATE_LIMIT_BURST", 60, int, 1),
            request_timeout_s=_num(e, "HUNGREZY_REQUEST_TIMEOUT_S", 2.0, float, 0.001),
            cache_ttl_s=_num(e, "HUNGREZY_CACHE_TTL_S", 60.0),
            cache_max_entries=_num(e, "HUNGREZY_CACHE_MAX_ENTRIES", 10_000, int, 1),
            redis_url=e.get("HUNGREZY_REDIS_URL") or None,
            warmup=_bool(e.get("HUNGREZY_WARMUP"), True),
            log_level=(e.get("HUNGREZY_LOG_LEVEL") or "INFO").upper(),
            log_json=_bool(e.get("HUNGREZY_LOG_JSON"), True),
        )
