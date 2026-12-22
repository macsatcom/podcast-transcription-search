from app.config import settings
from app.utils.ratelimit import LoginThrottle, SlidingWindowLimiter, client_ip


def test_limiter_blocks_after_limit():
    lim = SlidingWindowLimiter(limit=2, window_s=60)
    assert lim.hit("ip", now=0) and lim.hit("ip", now=1) and not lim.hit("ip", now=2)
    assert lim.hit("ip", now=61)


def test_limiter_keys_are_independent():
    lim = SlidingWindowLimiter(limit=1, window_s=60)
    assert lim.hit("a", now=0)
    assert lim.hit("b", now=0)
    assert not lim.hit("a", now=1)


def test_limiter_drops_empty_keys():
    lim = SlidingWindowLimiter(limit=1, window_s=60)
    lim.hit("a", now=0)
    lim._prune("a", now=200)
    assert "a" not in lim._hits


def test_limiter_sweeps_stale_keys_when_many_tracked(monkeypatch):
    import app.utils.ratelimit as rl

    monkeypatch.setattr(rl, "MAX_TRACKED_KEYS", 2)
    lim = SlidingWindowLimiter(limit=1, window_s=60)
    for i in range(3):
        lim.hit(f"ip{i}", now=0)
    lim.hit("new", now=100)
    assert set(lim._hits) == {"new"}


def test_login_throttle_locks_for_full_lockout_after_5th_failure():
    clock = {"t": 0.0}
    throttle = LoginThrottle(5, 900, 900, clock=lambda: clock["t"])
    for minute in (0, 1, 2, 3, 14):
        clock["t"] = minute * 60
        assert not throttle.is_locked("ip")
        throttle.record_failure("ip")
    clock["t"] = 16 * 60
    assert throttle.is_locked("ip")
    clock["t"] = 14 * 60 + 900 - 1
    assert throttle.is_locked("ip")
    clock["t"] = 14 * 60 + 900
    assert not throttle.is_locked("ip")


def test_login_throttle_spread_failures_do_not_lock():
    clock = {"t": 0.0}
    throttle = LoginThrottle(5, 900, 900, clock=lambda: clock["t"])
    for minute in (0, 5, 10, 15, 20):
        clock["t"] = minute * 60
        throttle.record_failure("ip")
    assert not throttle.is_locked("ip")


def _request(xff):
    from starlette.requests import Request

    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "headers": headers, "client": ("10.0.0.1", 1234)})


def test_client_ip_uses_rightmost_forwarded_entry(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    assert client_ip(_request("1.1.1.1, 9.9.9.9")) == "9.9.9.9"
    assert client_ip(_request("8.8.8.8, 9.9.9.9")) == "9.9.9.9"


def test_client_ip_ignores_forwarded_when_untrusted(monkeypatch):
    monkeypatch.setattr(settings, "trust_proxy_headers", False)
    assert client_ip(_request("1.1.1.1, 9.9.9.9")) == "10.0.0.1"
