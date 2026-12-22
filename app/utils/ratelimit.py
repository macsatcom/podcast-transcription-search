"""In-memory sliding-window rate limiting (per process; each portal is its own process)."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request

from app.config import settings


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: int):
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> deque[float]:
        hits = self._hits[key]
        while hits and hits[0] <= now - self.window_s:
            hits.popleft()
        return hits

    def is_limited(self, key: str, now: float | None = None) -> bool:
        """Return True if ``key`` is at its limit, without recording a hit."""
        now = time.monotonic() if now is None else now
        return len(self._prune(key, now)) >= self.limit

    def hit(self, key: str, now: float | None = None) -> bool:
        """Record a hit for ``key``; return False when the limit is exceeded."""
        now = time.monotonic() if now is None else now
        hits = self._prune(key, now)
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


def client_ip(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def ratelimit_dependency(limiter: SlidingWindowLimiter) -> Callable[[Request], None]:
    def _dependency(request: Request) -> None:
        if not limiter.hit(client_ip(request)):
            raise HTTPException(status_code=429, detail="rate limit exceeded")

    return _dependency
