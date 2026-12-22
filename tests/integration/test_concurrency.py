import asyncio

import pytest
from sqlalchemy import delete

from app.config import settings as env_settings
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.services import queue_manager, setting_keys
from app.services.queue_manager import EpisodeQueue
from app.services.settings_service import get_max_concurrent_processing

KEY = setting_keys.MAX_CONCURRENT_PROCESSING


@pytest.fixture
async def clean(db_session):
    await db_session.execute(delete(Setting).where(Setting.key == KEY))
    await db_session.commit()
    yield db_session
    await db_session.rollback()
    await db_session.execute(delete(Setting).where(Setting.key == KEY))
    await db_session.commit()


@pytest.fixture
async def podcast(db_session):
    p = Podcast(title="Concurrency test", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


async def _episodes(db_session, podcast, n, prefix) -> list[str]:
    eps = [
        Episode(podcast_id=podcast.id, guid=f"{prefix}-{i}", title=f"{prefix}-{i}", audio_url="https://e.com/a.mp3")
        for i in range(n)
    ]
    db_session.add_all(eps)
    await db_session.commit()
    return [str(e.id) for e in eps]


class Blocking:
    """Fake process_episode that blocks until released and tracks concurrency."""

    def __init__(self):
        self.release = asyncio.Event()
        self.active = 0
        self.peak = 0
        self.done: list[str] = []

    async def __call__(self, episode_id):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await self.release.wait()
        finally:
            self.active -= 1
            self.done.append(episode_id)


async def _until(cond, timeout=5.0):
    for _ in range(int(timeout / 0.02)):
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached")


# --- settings ---


@pytest.mark.parametrize("bad", ["0", "9", "abc", "1.5", "²"])
async def test_put_rejects_invalid_concurrency(client, clean, bad):
    resp = await client.put("/api/settings", json={KEY: bad})
    assert resp.status_code == 422


async def test_put_allows_empty_concurrency(client, clean, monkeypatch):
    monkeypatch.setattr(queue_manager.episode_queue, "resize", lambda n: None)
    resp = await client.put("/api/settings", json={KEY: ""})
    assert resp.status_code == 200


async def test_effective_value_falls_back_to_env(clean, monkeypatch):
    monkeypatch.setattr(env_settings, "max_concurrent_processing", 3)
    assert await get_max_concurrent_processing(clean) == 3
    clean.add(Setting(key=KEY, value=""))
    await clean.flush()
    assert await get_max_concurrent_processing(clean) == 3
    monkeypatch.setattr(env_settings, "max_concurrent_processing", 20)
    assert await get_max_concurrent_processing(clean) == 8


async def test_effective_value_uses_db(clean, monkeypatch):
    monkeypatch.setattr(env_settings, "max_concurrent_processing", 2)
    clean.add(Setting(key=KEY, value="5"))
    await clean.flush()
    assert await get_max_concurrent_processing(clean) == 5


async def test_put_triggers_resize_on_change(client, clean, monkeypatch):
    monkeypatch.setattr(env_settings, "max_concurrent_processing", 2)
    calls: list[int] = []
    monkeypatch.setattr(queue_manager.episode_queue, "resize", calls.append)
    resp = await client.put("/api/settings", json={KEY: "4"})
    assert resp.status_code == 200
    assert calls == [4]
    await client.put("/api/settings", json={KEY: "4"})
    assert calls == [4]
    await client.put("/api/settings", json={KEY: ""})
    assert calls == [4, 2]


async def test_get_settings_returns_concurrency(client, clean):
    clean.add(Setting(key=KEY, value="3"))
    await clean.commit()
    assert (await client.get("/api/settings")).json()[KEY] == "3"


# --- queue ---


async def test_start_uses_db_value(clean, monkeypatch):
    monkeypatch.setattr(env_settings, "max_concurrent_processing", 2)
    clean.add(Setting(key=KEY, value="3"))
    await clean.commit()
    q = EpisodeQueue()
    await q.start()
    try:
        assert q.status()["workers"] == 3
        assert len([w for w in q._workers.values() if not w.done()]) == 3
    finally:
        await q.stop()


async def test_resize_grow_runs_more_concurrently(db_session, podcast, monkeypatch):
    fake = Blocking()
    monkeypatch.setattr(queue_manager, "process_episode", fake)
    ids = await _episodes(db_session, podcast, 4, "grow")
    q = EpisodeQueue()
    q._worker_count = 1
    await q.start()
    try:
        await q.enqueue_episodes(ids)
        await _until(lambda: fake.active == 1)
        await asyncio.sleep(0.1)
        assert fake.active == 1
        q.resize(3)
        await _until(lambda: fake.active == 3)
        assert q.status()["workers"] == 3
        fake.release.set()
        await _until(lambda: len(fake.done) == 4)
    finally:
        fake.release.set()
        await q.stop()


async def test_resize_shrink_lets_running_finish(db_session, podcast, monkeypatch):
    fake = Blocking()
    monkeypatch.setattr(queue_manager, "process_episode", fake)
    ids = await _episodes(db_session, podcast, 6, "shrink")
    q = EpisodeQueue()
    q._worker_count = 3
    await q.start()
    try:
        await q.enqueue_episodes(ids)
        await _until(lambda: fake.active == 3)
        q.resize(1)
        await asyncio.sleep(0.1)
        assert fake.active == 3  # nothing cancelled
        fake.release.set()
        await _until(lambda: len(fake.done) == 6)
        assert sorted(fake.done) == sorted(ids)
        await _until(lambda: len([w for w in q._workers.values() if not w.done()]) == 1)
    finally:
        fake.release.set()
        await q.stop()


async def test_shrink_then_concurrency_bounded(db_session, podcast, monkeypatch):
    fake = Blocking()
    monkeypatch.setattr(queue_manager, "process_episode", fake)
    first = await _episodes(db_session, podcast, 3, "b1")
    q = EpisodeQueue()
    q._worker_count = 3
    await q.start()
    try:
        await q.enqueue_episodes(first)
        await _until(lambda: fake.active == 3)
        q.resize(1)
        fake.release.set()
        await _until(lambda: len(fake.done) == 3)
        await _until(lambda: len([w for w in q._workers.values() if not w.done()]) == 1)
        fake.release.clear()
        fake.peak = 0
        second = await _episodes(db_session, podcast, 3, "b2")
        await q.enqueue_episodes(second)
        await _until(lambda: fake.active == 1)
        await asyncio.sleep(0.2)
        assert fake.peak == 1
        fake.release.set()
        await _until(lambda: len(fake.done) == 6)
    finally:
        fake.release.set()
        await q.stop()


async def test_queued_item_not_lost_on_shrink(db_session, podcast, monkeypatch):
    fake = Blocking()
    fake.release.set()
    monkeypatch.setattr(queue_manager, "process_episode", fake)
    (eid,) = await _episodes(db_session, podcast, 1, "lost")
    q = EpisodeQueue()
    q._worker_count = 0
    await q.start()
    try:
        # Only worker 1 exists and is blocked in queue.get() (target 2 lets it past the pre-check).
        q._worker_count = 2
        q._workers[1] = asyncio.create_task(q._worker(1))
        await asyncio.sleep(0.05)
        # Shrink below its index, then hand it an item: it must put the item back, not drop it.
        q._worker_count = 1
        q.enqueue_episode(eid)
        await asyncio.wait_for(q._workers[1], timeout=3)
        assert fake.done == []
        assert q.get_queued_ids() == [eid]
        q.resize(1)
        await _until(lambda: fake.done == [eid])
    finally:
        await q.stop()
