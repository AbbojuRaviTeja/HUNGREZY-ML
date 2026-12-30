"""Response cache for recommendation results.

Why cache: a feed is usually requested again within seconds (back navigation, a second tab,
pagination over the same list), and ranking costs milliseconds of CPU per request while a
cache hit costs microseconds.

Key:  <model version>:<route>:<hash(user id)>:<hash(canonical request JSON)>
    * the model version is part of the key, so loading a new model invalidates everything
      at once without a scan (old entries simply expire);
    * the user id is hashed: raw ids never sit in Redis or in key listings;
    * every request field is in the hash (location, hour, exclusions, ...), so a different
      context is a different entry, never a stale one.
Invalidation:
    * TTL (HUNGREZY_CACHE_TTL_S, default 60 s) bounds staleness for everything;
    * a user's entries are dropped when their pushed preferences change;
    * POST /models/reload clears the whole cache.
Backends: in-process LRU (default; per replica) or Redis (HUNGREZY_REDIS_URL; shared by
replicas, survives restarts). Redis being down never fails a request: a failed lookup is a
miss, a failed write is skipped, and both are counted (hungrezy_cache_requests_total
{result="error"}).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol

log = logging.getLogger("hungrezy.service.cache")


class CacheBackend(Protocol):
    def get(self, key: str) -> bytes | None: ...
    def set(self, key: str, value: bytes, ttl: float) -> None: ...
    def delete_matching(self, part: str) -> int: ...
    def clear(self) -> None: ...


class MemoryCache:
    """Thread-safe LRU with per-entry expiry."""

    def __init__(self, max_entries: int = 10_000, clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            expires, value = hit
            if expires <= self.clock():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: bytes, ttl: float) -> None:
        with self._lock:
            self._data[key] = (self.clock() + ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def delete_matching(self, part: str) -> int:
        with self._lock:
            keys = [k for k in self._data if part in k]
            for k in keys:
                del self._data[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class RedisCache:
    def __init__(self, client: Any, namespace: str = "hungrezy:rec:") -> None:
        self.client = client
        self.ns = namespace

    @classmethod
    def from_url(cls, url: str) -> RedisCache:
        import redis

        # Short timeouts: a slow cache must not make a request slower than no cache.
        return cls(redis.Redis.from_url(url, socket_timeout=0.05, socket_connect_timeout=0.2))

    def get(self, key: str) -> bytes | None:
        return self.client.get(self.ns + key)

    def set(self, key: str, value: bytes, ttl: float) -> None:
        self.client.set(self.ns + key, value, px=max(1, int(ttl * 1000)))

    def delete_matching(self, part: str) -> int:
        keys = list(self.client.scan_iter(match=f"{self.ns}*{part}*", count=500))
        return int(self.client.delete(*keys)) if keys else 0

    def clear(self) -> None:
        self.delete_matching("")


def _digest(s: str, n: int) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


class ResponseCache:
    """Cache front-end: keys, JSON, TTL, metrics, and failure isolation."""

    def __init__(self, backend: CacheBackend | None, ttl: float, metrics: Any = None) -> None:
        self.backend = backend if ttl > 0 else None
        self.ttl = ttl
        self.metrics = metrics

    @property
    def enabled(self) -> bool:
        return self.backend is not None

    @property
    def kind(self) -> str:
        if self.backend is None:
            return "off"
        return "redis" if isinstance(self.backend, RedisCache) else "memory"

    @staticmethod
    def user_tag(user_id: str) -> str:
        return "u" + _digest(user_id, 16)

    def key(self, version: str, route: str, user_id: str, payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return f"{version}:{route}:{self.user_tag(user_id)}:{_digest(canonical, 32)}"

    def _count(self, result: str) -> None:
        if self.metrics is not None:
            self.metrics.cache.labels(result).inc()

    def get(self, key: str) -> dict | None:
        if self.backend is None:
            return None
        try:
            raw = self.backend.get(key)
        except Exception as e:  # a cache outage degrades to a miss, never to an error
            self._count("error")
            log.warning("cache read failed", extra={"error": type(e).__name__})
            return None
        if raw is None:
            self._count("miss")
            return None
        self._count("hit")
        return json.loads(raw)

    def set(self, key: str, value: dict) -> None:
        if self.backend is None:
            return
        try:
            self.backend.set(key, json.dumps(value, default=str).encode(), self.ttl)
        except Exception as e:
            self._count("error")
            log.warning("cache write failed", extra={"error": type(e).__name__})

    def invalidate_user(self, user_id: str) -> None:
        if self.backend is None:
            return
        try:
            self.backend.delete_matching(f":{self.user_tag(user_id)}:")
        except Exception as e:
            self._count("error")
            log.warning("cache invalidation failed", extra={"error": type(e).__name__})

    def clear(self) -> None:
        if self.backend is None:
            return
        try:
            self.backend.clear()
        except Exception as e:
            self._count("error")
            log.warning("cache clear failed", extra={"error": type(e).__name__})


def build_cache(ttl: float, max_entries: int, redis_url: str | None, metrics=None) -> ResponseCache:
    if ttl <= 0:
        return ResponseCache(None, 0, metrics)
    backend: CacheBackend = (
        RedisCache.from_url(redis_url) if redis_url else MemoryCache(max_entries)
    )
    return ResponseCache(backend, ttl, metrics)
