"""Token-bucket rate limiting per caller.

Each caller has a bucket of `burst` tokens that refills at `per_minute / 60` tokens per
second; a request takes one token, and an empty bucket answers 429 with Retry-After. This
allows short bursts (a page load firing several requests) while capping the sustained rate.

The buckets live in this process. With several replicas each enforces its own limit, so the
effective cluster limit is replicas x per_minute; the backend's own rate limiting (NestJS
throttler) is the user-facing control, this one protects the model servers from a runaway
caller. Idle buckets are dropped so memory stays bounded.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable


class TokenBucketLimiter:
    def __init__(
        self,
        per_minute: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_callers: int = 10_000,
    ) -> None:
        if per_minute < 0 or burst < 1:
            raise ValueError("need per_minute >= 0 and burst >= 1")
        self.rate = per_minute / 60.0
        self.burst = float(burst)
        self.clock = clock
        self.max_callers = max_callers
        self._buckets: dict[str, tuple[float, float]] = {}  # caller -> (tokens, last time)
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.rate > 0

    def acquire(self, caller: str) -> float:
        """0.0 if allowed, else the seconds to wait before a token is available."""
        if not self.enabled:
            return 0.0
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(caller, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[caller] = (tokens - 1.0, now)
                allowed = 0.0
            else:
                self._buckets[caller] = (tokens, now)
                allowed = (1.0 - tokens) / self.rate
            if len(self._buckets) > self.max_callers:
                self._evict(now)
        return allowed

    def _evict(self, now: float) -> None:
        full_after = self.burst / self.rate
        stale = [c for c, (_, t) in self._buckets.items() if now - t >= full_after]
        for c in stale:  # a bucket idle long enough to be full again carries no state
            del self._buckets[c]

    @staticmethod
    def retry_after(wait: float) -> str:
        return str(max(1, math.ceil(wait)))
