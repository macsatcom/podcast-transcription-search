from app.utils.ratelimit import SlidingWindowLimiter


def test_limiter_blocks_after_limit():
    lim = SlidingWindowLimiter(limit=2, window_s=60)
    assert lim.hit("ip", now=0) and lim.hit("ip", now=1) and not lim.hit("ip", now=2)
    assert lim.hit("ip", now=61)


def test_limiter_keys_are_independent():
    lim = SlidingWindowLimiter(limit=1, window_s=60)
    assert lim.hit("a", now=0)
    assert lim.hit("b", now=0)
    assert not lim.hit("a", now=1)


def test_limiter_is_limited_does_not_record():
    lim = SlidingWindowLimiter(limit=1, window_s=60)
    assert not lim.is_limited("a", now=0)
    assert not lim.is_limited("a", now=0)
    lim.hit("a", now=0)
    assert lim.is_limited("a", now=1)
    assert not lim.is_limited("a", now=61)
