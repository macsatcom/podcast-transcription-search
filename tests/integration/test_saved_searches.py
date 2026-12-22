import importlib.util
import json
import uuid
from datetime import UTC, datetime

import pytest_asyncio
from sqlalchemy import delete, text

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.saved_search import SavedSearch
from app.models.setting import Setting
from app.models.transcript import Transcript
from app.services import saved_searches

HA_URL = "http://homeassistant.local:8123/api/webhook/secret-hook-id"


@pytest_asyncio.fixture
async def world(db_session):
    db_session.add(Setting(key="notify_url", value=HA_URL))
    pods, eps = [], []
    for name, body in (("Pod A", "vi taler om klimapolitik og vindmøller"), ("Pod B", "en episode om fodbold")):
        p = Podcast(id=uuid.uuid4(), title=name, auto_process=False)
        db_session.add(p)
        await db_session.flush()
        e = Episode(
            id=uuid.uuid4(),
            podcast_id=p.id,
            guid=f"g-{uuid.uuid4()}",
            title=f"{name} ep",
            audio_url="https://example.com/a.mp3",
            published_at=datetime(2024, 1, 1, tzinfo=UTC),
            status="ready",
            media_type="podcast",
        )
        db_session.add(e)
        await db_session.flush()
        db_session.add(Transcript(id=uuid.uuid4(), episode_id=e.id, full_text=body, detected_language="da"))
        pods.append(p)
        eps.append(e)
    await db_session.commit()
    pod_ids = [p.id for p in pods]
    yield {"pods": pods, "eps": eps}
    await db_session.rollback()
    await db_session.execute(delete(SavedSearch))
    await db_session.execute(delete(Setting).where(Setting.key == "notify_url"))
    await db_session.execute(delete(Podcast).where(Podcast.id.in_(pod_ids)))
    await db_session.commit()


async def _add(db_session, query, podcast_ids=None, mode="fts"):
    s = SavedSearch(query=query, mode=mode, podcast_ids=podcast_ids or [])
    db_session.add(s)
    await db_session.commit()
    return s


async def test_match_notifies_once_and_rerun_is_silent(db_session, world, httpx_mock):
    s = await _add(db_session, "klimapolitik")
    httpx_mock.add_response(url=HA_URL)
    ep = world["eps"][0]
    await saved_searches.check_episode(ep.id)
    payload = json.loads(httpx_mock.get_request().content)
    assert payload == {"event": "saved_search_hit", "title": "Saved search: klimapolitik", "body": "Pod A: Pod A ep"}
    await db_session.refresh(s)
    assert s.last_notified_episode_ids == [str(ep.id)]
    await saved_searches.check_episode(ep.id)
    assert len(httpx_mock.get_requests()) == 1


async def test_non_matching_episode_is_silent(db_session, world, httpx_mock):
    await _add(db_session, "klimapolitik")
    await saved_searches.check_episode(world["eps"][1].id)
    assert httpx_mock.get_requests() == []


async def test_podcast_filter_excludes_other_podcasts(db_session, world, httpx_mock):
    await _add(db_session, "episode OR klimapolitik", podcast_ids=[str(world["pods"][1].id)])
    await saved_searches.check_episode(world["eps"][0].id)
    assert httpx_mock.get_requests() == []


async def test_check_swallows_search_errors(db_session, world, monkeypatch, httpx_mock):
    await _add(db_session, "klimapolitik")

    async def boom(*a, **k):
        raise RuntimeError("search down")

    monkeypatch.setattr(saved_searches, "hybrid_search", boom)
    await saved_searches.check_episode(world["eps"][0].id)
    assert httpx_mock.get_requests() == []


async def test_no_url_sends_and_records_nothing(db_session, world, httpx_mock):
    s = await _add(db_session, "klimapolitik")
    await db_session.execute(delete(Setting).where(Setting.key == "notify_url"))
    await db_session.commit()
    await saved_searches.check_episode(world["eps"][0].id)
    await db_session.refresh(s)
    assert s.last_notified_episode_ids == []
    assert httpx_mock.get_requests() == []


async def test_notified_ids_are_capped():
    ids = [str(i) for i in range(saved_searches.NOTIFIED_IDS_CAP + 5)]
    assert saved_searches.cap_ids(ids) == ids[-saved_searches.NOTIFIED_IDS_CAP :]


async def test_crud_and_validation(client, db_session, world):
    pid = str(world["pods"][0].id)
    r = await client.post("/api/saved-searches", json={"query": "klima", "mode": "fts", "podcast_ids": [pid]})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    assert r.json()["podcast_ids"] == [pid]
    for bad in (
        {"query": "   ", "mode": "fts"},
        {"query": "x" * 501, "mode": "fts"},
        {"query": "ok", "mode": "bogus"},
        {"query": "ok", "mode": "fts", "podcast_ids": ["not-a-uuid"]},
        {"query": "ok", "mode": "fts", "podcast_ids": [str(uuid.uuid4())]},
    ):
        assert (await client.post("/api/saved-searches", json=bad)).status_code == 422, bad
    listed = (await client.get("/api/saved-searches")).json()
    assert [s["id"] for s in listed] == [sid]
    assert "last_notified_episode_ids" not in listed[0]
    assert (await client.delete(f"/api/saved-searches/{sid}")).status_code == 204
    assert (await client.delete(f"/api/saved-searches/{sid}")).status_code == 404
    assert (await client.get("/api/saved-searches")).json() == []


async def test_saved_search_cap(client, db_session, monkeypatch):
    monkeypatch.setattr("app.routers.api_saved_searches.MAX_SAVED_SEARCHES", 1)
    assert (await client.post("/api/saved-searches", json={"query": "a", "mode": "fts"})).status_code == 201
    assert (await client.post("/api/saved-searches", json={"query": "b", "mode": "fts"})).status_code == 409
    await db_session.execute(delete(SavedSearch))
    await db_session.commit()


async def test_migration_0014_is_idempotent(test_engine):
    spec = importlib.util.spec_from_file_location("m0014", "alembic/versions/0014_saved_searches.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    async with test_engine.begin() as conn:
        for _ in range(2):
            for stmt in mod.UPGRADE_SQL:
                await conn.execute(text(stmt))
        cols = {
            r[0]
            for r in await conn.execute(
                text("SELECT column_name FROM information_schema.columns WHERE table_name = 'saved_searches'")
            )
        }
    assert cols == {"id", "query", "mode", "podcast_ids", "created_at", "last_notified_episode_ids"}
