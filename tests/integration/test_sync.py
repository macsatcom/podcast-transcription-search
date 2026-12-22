import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete, func, select, update

from app.adapters.base import EpisodeMetadata
from app.adapters.rss import RSSSourceAdapter
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.source_config import SourceConfig
from app.services import sync


def _meta(guid: str) -> EpisodeMetadata:
    return EpisodeMetadata(
        guid=guid,
        title=guid,
        description=None,
        audio_url=f"https://example.com/{guid}.mp3",
        duration_seconds=None,
        published_at=None,
        cover_url=None,
    )


@pytest.fixture
async def podcast(db_session):
    p = Podcast(title="Sync test", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(SourceConfig).where(SourceConfig.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


@pytest.fixture
async def isolated(db_session):
    # Only sources created by the test should be considered by sync_due/sync_all.
    await db_session.execute(update(SourceConfig).values(enabled=False))
    await db_session.commit()


async def _add_source(db_session, podcast, source_type="rss", **kw) -> SourceConfig:
    cfg = SourceConfig(podcast_id=podcast.id, source_type=source_type, url="https://example.com/feed", **kw)
    db_session.add(cfg)
    await db_session.commit()
    return cfg


@pytest.fixture
async def seeded_rss_source(db_session, podcast, isolated):
    return await _add_source(db_session, podcast)


@pytest.fixture
def slow_poll(monkeypatch):
    async def discover(self, url):
        await asyncio.sleep(0.2)
        return [_meta("ep-1"), _meta("ep-2")]

    monkeypatch.setattr(RSSSourceAdapter, "discover_new", discover)


@pytest.fixture
def failing_poll(monkeypatch):
    async def discover(self, url):
        raise RuntimeError("feed down")

    monkeypatch.setattr(RSSSourceAdapter, "discover_new", discover)


async def _reload(db_session, cfg) -> SourceConfig:
    cfg_id = cfg.id
    db_session.expire_all()
    return await db_session.get(SourceConfig, cfg_id)


async def _episode_count(db_session, podcast) -> int:
    return (await db_session.execute(select(func.count()).where(Episode.podcast_id == podcast.id))).scalar_one()


async def test_concurrent_sync_same_source_returns_already_running(db_session, podcast, seeded_rss_source, slow_poll):
    results = await asyncio.gather(sync.sync_source(seeded_rss_source.id), sync.sync_source(seeded_rss_source.id))
    assert {r.status for r in results} == {"ok", "already_running"}
    ok = next(r for r in results if r.status == "ok")
    assert ok.new == 2
    assert await _episode_count(db_session, podcast) == 2

    again = await sync.sync_source(seeded_rss_source.id)
    assert again.status == "ok"
    assert again.new == 0
    assert again.skipped == 0
    assert await _episode_count(db_session, podcast) == 2


async def test_failure_sets_backoff(db_session, seeded_rss_source, failing_poll):
    r = await sync.sync_source(seeded_rss_source.id)
    assert r.status == "error"
    assert "feed down" in r.error
    cfg = await _reload(db_session, seeded_rss_source)
    now = datetime.now(UTC)
    assert cfg.consecutive_failures == 1
    assert "feed down" in cfg.last_error
    assert cfg.last_error_at is not None
    assert cfg.last_polled_at is not None
    assert abs((cfg.next_retry_at - now) - timedelta(minutes=5)) < timedelta(seconds=30)

    await sync.sync_source(seeded_rss_source.id)
    cfg = await _reload(db_session, seeded_rss_source)
    assert cfg.consecutive_failures == 2
    assert abs((cfg.next_retry_at - datetime.now(UTC)) - timedelta(minutes=15)) < timedelta(seconds=30)


async def test_backoff_caps_at_120_minutes(db_session, seeded_rss_source, failing_poll):
    await db_session.execute(
        update(SourceConfig).where(SourceConfig.id == seeded_rss_source.id).values(consecutive_failures=7)
    )
    await db_session.commit()
    await sync.sync_source(seeded_rss_source.id)
    cfg = await _reload(db_session, seeded_rss_source)
    assert cfg.consecutive_failures == 8
    assert abs((cfg.next_retry_at - datetime.now(UTC)) - timedelta(minutes=120)) < timedelta(seconds=30)


async def test_success_clears_failure_state(db_session, seeded_rss_source, slow_poll):
    await db_session.execute(
        update(SourceConfig)
        .where(SourceConfig.id == seeded_rss_source.id)
        .values(consecutive_failures=3, next_retry_at=datetime.now(UTC), last_error="old")
    )
    await db_session.commit()
    r = await sync.sync_source(seeded_rss_source.id)
    assert r.status == "ok"
    cfg = await _reload(db_session, seeded_rss_source)
    assert cfg.consecutive_failures == 0
    assert cfg.next_retry_at is None
    assert cfg.last_success_at is not None
    assert cfg.last_result_new == 2
    assert cfg.last_result_skipped == 0


async def test_sync_due_selects_by_interval_and_retry(db_session, podcast, isolated, monkeypatch):
    now = datetime.now(UTC)
    never = await _add_source(db_session, podcast)
    stale = await _add_source(db_session, podcast, last_polled_at=now - timedelta(minutes=400))
    fresh = await _add_source(db_session, podcast, last_polled_at=now - timedelta(minutes=10))
    retry_due = await _add_source(
        db_session, podcast, last_polled_at=now - timedelta(minutes=1), next_retry_at=now - timedelta(seconds=5)
    )
    retry_later = await _add_source(
        db_session, podcast, last_polled_at=now - timedelta(minutes=400), next_retry_at=now + timedelta(minutes=5)
    )
    short_interval = await _add_source(
        db_session, podcast, last_polled_at=now - timedelta(minutes=10), poll_interval_minutes=5
    )
    disabled = await _add_source(db_session, podcast, enabled=False)

    called = []

    async def fake_sync_source(source_id):
        called.append(source_id)
        return sync.SyncResult(source_id=str(source_id), status="ok")

    monkeypatch.setattr(sync, "sync_source", fake_sync_source)
    results = await sync.sync_due_sources()
    assert set(called) == {never.id, stale.id, retry_due.id, short_interval.id}
    assert fresh.id not in called and retry_later.id not in called and disabled.id not in called
    assert len(results) == 4


async def test_abs_dispatch_used_for_abs_source(db_session, podcast, isolated, monkeypatch):
    cfg = await _add_source(db_session, podcast, source_type="abs")
    calls = []

    async def fake_abs(source_id, adapter=None):
        calls.append(("abs", source_id))
        return (3, 0)

    async def fake_rss(source_id, adapter=None):
        calls.append(("rss", source_id))
        return (0, 0)

    monkeypatch.setattr(sync.abs_poller, "poll_abs_source", fake_abs)
    monkeypatch.setattr(sync.rss_poller, "poll_feed", fake_rss)
    r = await sync.sync_source(cfg.id)
    assert r.status == "ok" and r.new == 3
    assert calls == [("abs", cfg.id)]


async def test_sync_all_skips_disabled_and_respects_lock(db_session, podcast, isolated, slow_poll):
    a = await _add_source(db_session, podcast)
    off = await _add_source(db_session, podcast, enabled=False)

    running = asyncio.create_task(sync.sync_source(a.id))
    await asyncio.sleep(0.05)
    results = await sync.sync_all()
    await running

    assert [(r.source_id, r.status) for r in results] == [(str(a.id), "already_running")]
    assert str(off.id) not in {r.source_id for r in results}
    state = sync.get_sync_state()
    assert state["running"] is False
    assert state["started_at"] is not None
    assert state["results"] == [
        {"source_id": str(a.id), "status": "already_running", "new": 0, "skipped": 0, "error": None}
    ]


async def test_manual_poll_syncs_all_configs_and_reports_errors(client, db_session, podcast, isolated, monkeypatch):
    rss = await _add_source(db_session, podcast)
    abs_cfg = await _add_source(db_session, podcast, source_type="abs")

    async def ok_rss(source_id, adapter=None):
        return (1, 0)

    async def failing_abs(source_id, adapter=None):
        raise RuntimeError("abs down")

    monkeypatch.setattr(sync.rss_poller, "poll_feed", ok_rss)
    monkeypatch.setattr(sync.abs_poller, "poll_abs_source", failing_abs)
    resp = await client.post(f"/api/podcasts/{podcast.id}/poll")
    assert resp.status_code == 200
    by_id = {r["source_id"]: r for r in resp.json()["results"]}
    assert by_id[str(rss.id)]["status"] == "ok"
    assert by_id[str(abs_cfg.id)]["status"] == "error"
    assert "abs down" in by_id[str(abs_cfg.id)]["error"]
