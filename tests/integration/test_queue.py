import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import delete

from app.adapters.rss import RSSSourceAdapter
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.services import queue_manager
from app.services.queue_manager import EpisodeQueue


@pytest.fixture
async def podcast(db_session):
    p = Podcast(title="Queue test", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


async def _add_episode(db_session, podcast, guid, **kw) -> Episode:
    ep = Episode(podcast_id=podcast.id, guid=guid, title=guid, audio_url=f"https://example.com/{guid}.mp3", **kw)
    db_session.add(ep)
    await db_session.commit()
    return ep


async def _reload(db_session, ep) -> Episode:
    ep_id = ep.id
    db_session.expire_all()
    return await db_session.get(Episode, ep_id)


def _idle_queue() -> EpisodeQueue:
    q = EpisodeQueue()
    q._worker_count = 0
    return q


@pytest.fixture
def fetch_calls(monkeypatch):
    calls = {"n": 0, "exc": None}

    async def fetch(self, url):
        calls["n"] += 1
        raise calls["exc"]

    monkeypatch.setattr(RSSSourceAdapter, "fetch_audio", fetch)
    return calls


def _http_503(url="https://example.com/a.mp3") -> httpx.HTTPStatusError:
    req = httpx.Request("GET", url)
    return httpx.HTTPStatusError("Server error '503'", request=req, response=httpx.Response(503, request=req))


async def test_start_requeues_interrupted_episodes(db_session, podcast):
    a = await _add_episode(db_session, podcast, "int-a", status="transcribing")
    b = await _add_episode(db_session, podcast, "int-b", status="transcribing")
    untouched = await _add_episode(db_session, podcast, "plain-new", status="new")
    q = _idle_queue()
    await q.start()
    try:
        queued = set(q.get_queued_ids())
        assert {str(a.id), str(b.id)} <= queued
        # `new` episodes of non-auto podcasts were never started; don't spend money on them.
        assert str(untouched.id) not in queued
        assert (await _reload(db_session, a)).status == "new"
    finally:
        await q.stop()


async def test_transient_error_retried_after_next_retry_at(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "transient")
    fetch_calls["exc"] = _http_503()
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert ep.error_message.startswith("download: ")
    assert "503" in ep.error_message
    assert ep.retry_count == 1
    delay = ep.next_retry_at - datetime.now(UTC)
    assert timedelta(minutes=9) < delay <= timedelta(minutes=10)

    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()

    ep.next_retry_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()
    await q.stale_check()
    assert str(ep.id) in q.get_queued_ids()


async def test_fourth_failure_not_retried(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "fourth", status="error", retry_count=3)
    fetch_calls["exc"] = _http_503()
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert ep.retry_count == 4
    assert ep.next_retry_at is None
    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()


async def test_non_transient_error_not_retried(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "permanent")
    fetch_calls["exc"] = ValueError("bad audio")
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert not ep.error_message.startswith(queue_manager.TRANSIENT_PREFIXES)
    assert "bad audio" in ep.error_message
    assert ep.next_retry_at is None
    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()


async def _drain(q: EpisodeQueue):
    for _ in range(100):
        if q._queue.empty() and not q._currently_processing:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("queue did not drain")


async def test_duplicate_enqueue_after_error_does_not_rerun(db_session, podcast, fetch_calls):
    ep = await _add_episode(db_session, podcast, "dup")
    fetch_calls["exc"] = _http_503()
    q = EpisodeQueue()
    q._worker_count = 1
    # Simulate a sync_due tick re-enqueueing the id while the first run is in flight.
    q._queue.put_nowait(str(ep.id))
    q._queue.put_nowait(str(ep.id))
    await q.start()
    try:
        await _drain(q)
        assert fetch_calls["n"] == 1

        # A manual retry always runs and restarts the retry budget.
        await q.enqueue_episodes([str(ep.id)], force=True)
        await _drain(q)
        assert fetch_calls["n"] == 2
        ep = await _reload(db_session, ep)
        assert ep.retry_count == 1
    finally:
        await q.stop()
