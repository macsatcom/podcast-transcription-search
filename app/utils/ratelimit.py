"""In-memory sliding-window rate limiting (per process; each portal is its own process)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request

from app.config import settings

MAX_TRACKED_KEYS = 10_000


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: int):
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float) -> deque[float]:
        hits = self._hits.get(key)
        if hits is None:
            return deque()
        while hits and hits[0] <= now - self.window_s:
            hits.popleft()
        if not hits:
            del self._hits[key]
        return hits

    def hit(self, key: str, now: float | None = None) -> bool:
        """Record a hit for ``key``; return False when the limit is exceeded."""
        now = time.monotonic() if now is None else now
        if len(self._hits) > MAX_TRACKED_KEYS:
            for other in list(self._hits):
                self._prune(other, now)
        hits = self._prune(key, now)
        if len(hits) >= self.limit:
            return False
        self._hits[key] = hits
        hits.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


class LoginThrottle:
    """``max_failures`` failures within ``window_s`` lock the key for ``lockout_s``."""

    def __init__(
        self,
        max_failures: int,
        window_s: int,
        lockout_s: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._failures = SlidingWindowLimiter(max_failures, window_s)
        self.lockout_s = lockout_s
        self.clock = clock
        self._locked_until: dict[str, float] = {}

    def is_locked(self, key: str) -> bool:
        until = self._locked_until.get(key)
        if until is None:
            return False
        if self.clock() < until:
            return True
        del self._locked_until[key]
        return False

    def record_failure(self, key: str) -> None:
        now = self.clock()
        self._failures.hit(key, now=now)
        if len(self._failures._prune(key, now)) >= self._failures.limit:
            self._locked_until[key] = now + self.lockout_s
            self._failures._hits.pop(key, None)


def client_ip(request: Request) -> str:
    if settings.trust_proxy_headers:
        # Right-most entry is the one appended by the trusted proxy; the rest is client-controlled.
        forwarded = request.headers.get("x-forwarded-for", "")
        last = forwarded.split(",")[-1].strip()
        if last:
            return last
    return request.client.host if request.client else "unknown"


def ratelimit_dependency(limiter: SlidingWindowLimiter) -> Callable[[Request], None]:
    def _dependency(request: Request) -> None:
        if not limiter.hit(client_ip(request)):
            raise HTTPException(status_code=429, detail="rate limit exceeded")

    return _dependency
