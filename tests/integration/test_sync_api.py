import asyncio
import logging
import random
import uuid
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, update

from app.adapters.base import EpisodeMetadata
from app.adapters.rss import RSSSourceAdapter
from app.database import get_db
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.portal import Portal
from app.models.source_config import SourceConfig
from app.routers import api_sync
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
    await db_session.execute(update(SourceConfig).values(enabled=False))
    p = Podcast(title="Sync API test", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(SourceConfig).where(SourceConfig.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


async def _add_source(db_session, podcast, url="https://example.com/feed") -> SourceConfig:
    cfg = SourceConfig(podcast_id=podcast.id, source_type="rss", url=url)
    db_session.add(cfg)
    await db_session.commit()
    return cfg


@pytest.fixture
def ok_poll(monkeypatch):
    async def discover(self, url):
        return [_meta(f"{url}-1"), _meta(f"{url}-2")]

    monkeypatch.setattr(RSSSourceAdapter, "discover_new", discover)


@pytest.fixture
def failing_poll(monkeypatch):
    async def discover(self, url):
        raise RuntimeError("feed down")

    monkeypatch.setattr(RSSSourceAdapter, "discover_new", discover)


async def test_sync_source_endpoint_returns_result(client, db_session, podcast, ok_poll):
    cfg = await _add_source(db_session, podcast)
    r = await client.post(f"/api/sources/{cfg.id}/sync")
    assert r.status_code == 200
    assert r.json() == {"source_id": str(cfg.id), "status": "ok", "new": 2, "skipped": 0, "error": None}


async def test_sync_source_endpoint_reports_error(client, db_session, podcast, failing_poll):
    cfg = await _add_source(db_session, podcast)
    r = await client.post(f"/api/sources/{cfg.id}/sync")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "error"
    assert body["error"] == "feed down"


async def test_sync_source_endpoint_unknown_source_is_404(client):
    r = await client.post("/api/sources/00000000-0000-0000-0000-000000000009/sync")
    assert r.status_code == 404


async def test_poll_podcast_with_multiple_sources(client, db_session, podcast, ok_poll):
    a = await _add_source(db_session, podcast, "https://example.com/a")
    b = await _add_source(db_session, podcast, "https://example.com/b")
    r = await client.post(f"/api/podcasts/{podcast.id}/poll")
    assert r.status_code == 200
    results = r.json()["results"]
    assert {x["source_id"] for x in results} == {str(a.id), str(b.id)}
    assert all(x["status"] == "ok" and x["new"] == 2 for x in results)


async def test_sync_all_starts_background_task(client, db_session, podcast, ok_poll):
    await _add_source(db_session, podcast)
    r = await client.post("/api/sync")
    assert r.status_code == 202
    assert r.json() == {"status": "started"}
    await api_sync._sync_task
    state = sync.get_sync_state()
    assert state["running"] is False
    assert [x["status"] for x in state["results"]] == ["ok"]


async def test_sync_all_conflict_when_running(client, db_session, podcast, monkeypatch):
    gate = asyncio.Event()

    async def discover(self, url):
        await gate.wait()
        return []

    monkeypatch.setattr(RSSSourceAdapter, "discover_new", discover)
    await _add_source(db_session, podcast)
    with patch.object(api_sync, "sync_all", wraps=sync.sync_all) as spy:
        assert (await client.post("/api/sync")).status_code == 202
        for _ in range(50):
            if sync.get_sync_state()["running"]:
                break
            await asyncio.sleep(0.01)
        r = await client.post("/api/sync")
        assert r.status_code == 409
        assert r.json() == {"status": "already_running"}
        assert spy.call_count == 1
        gate.set()
        await api_sync._sync_task


async def test_sync_all_background_failure_is_logged_and_reported(client, caplog, monkeypatch):
    async def boom():
        raise RuntimeError("abs unreachable")

    monkeypatch.setattr(api_sync, "sync_all", boom)
    # alembic's fileConfig (run by the test_engine fixture) disables pre-existing loggers.
    monkeypatch.setattr(api_sync.logger, "disabled", False)
    with caplog.at_level(logging.ERROR, logger="app.routers.api_sync"):
        assert (await client.post("/api/sync")).status_code == 202
        with pytest.raises(RuntimeError):
            await api_sync._sync_task
        await asyncio.sleep(0)  # let the done-callback run
    assert (await client.get("/api/sync/status")).json()["error"] == "abs unreachable"
    assert any("abs unreachable" in r.getMessage() and r.exc_info for r in caplog.records)
    sync._sync_state["error"] = None


async def test_sync_status(client, db_session, podcast, failing_poll):
    cfg = await _add_source(db_session, podcast)
    await client.post(f"/api/sources/{cfg.id}/sync")
    db_session.expire_all()  # the sync wrote through its own session
    r = await client.get("/api/sync/status")
    assert r.status_code == 200
    body = r.json()
    assert {"running", "started_at", "results", "next_scheduled_at", "sources"} <= body.keys()
    src = next(s for s in body["sources"] if s["id"] == str(cfg.id))
    assert src["podcast_title"] == "Sync API test"
    assert src["source_type"] == "rss"
    assert src["last_error"] == "feed down"
    assert src["consecutive_failures"] == 1
    assert src["next_retry_at"] is not None
    assert src["last_success_at"] is None


async def test_sync_status_reports_next_scheduled_run(client, monkeypatch):
    from datetime import UTC, datetime

    from app import main

    when = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    job = type("Job", (), {"next_run_time": when})()
    monkeypatch.setattr(main.scheduler, "get_job", lambda job_id: job if job_id == "sync_due" else None)
    r = await client.get("/api/sync/status")
    assert r.json()["next_scheduled_at"] == when.isoformat()


async def _portal_client(db_session, monkeypatch, tmp_path):
    portal = Portal(id=uuid.uuid4(), title="P", slug=f"p-{uuid.uuid4().hex[:8]}", port=random.randint(20000, 60000))
    db_session.add(portal)
    await db_session.flush()
    monkeypatch.setenv("PORTAL_ID", str(portal.id))
    from app.config import settings
    from app.portal_server import create_app

    monkeypatch.setattr(settings, "portal_images_dir", str(tmp_path / "portal_images"))
    app = create_app()

    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/api/sync"),
        ("get", "/api/sync/status"),
        ("post", "/api/sources/00000000-0000-0000-0000-000000000001/sync"),
    ],
)
async def test_sync_routes_absent_on_portal(db_session, monkeypatch, tmp_path, method, path):
    with patch.object(sync, "sync_all", AsyncMock()), patch.object(sync, "sync_source", AsyncMock()):
        async with await _portal_client(db_session, monkeypatch, tmp_path) as c:
            r = await getattr(c, method)(path)
    assert r.status_code == 404
