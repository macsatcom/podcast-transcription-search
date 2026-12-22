import json
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import delete, update

from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.source_config import SourceConfig
from app.services import notify, pipeline, sync

HA_URL = "http://homeassistant.local:8123/api/webhook/secret-hook-id"
NTFY_URL = "https://ntfy.example.com/podcasts"


async def _set(db_session, key, value):
    row = await db_session.get(Setting, key)
    if row:
        row.value = value
    else:
        db_session.add(Setting(key=key, value=value))
    await db_session.commit()


@pytest_asyncio.fixture(autouse=True)
async def _reset(db_session):
    for key in ("notify_url", "notify_on_ready"):
        row = await db_session.get(Setting, key)
        if row:
            await db_session.delete(row)
    await db_session.commit()
    yield
    for key in ("notify_url", "notify_on_ready"):
        row = await db_session.get(Setting, key)
        if row:
            await db_session.delete(row)
    await db_session.commit()


@pytest_asyncio.fixture
async def podcast(db_session):
    p = Podcast(title="Café Show", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(SourceConfig).where(SourceConfig.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


@pytest.fixture
def spawned(monkeypatch):
    coros = []
    monkeypatch.setattr(notify, "spawn", coros.append)
    return coros


async def test_ha_json_payload(db_session, httpx_mock):
    await _set(db_session, "notify_url", HA_URL)
    httpx_mock.add_response(url=HA_URL)
    await notify.notify("episode_ready", "T", "B")
    req = httpx_mock.get_request()
    assert json.loads(req.content) == {"event": "episode_ready", "title": "T", "body": "B"}


async def test_ntfy_text_and_sanitised_title(db_session, httpx_mock):
    await _set(db_session, "notify_url", NTFY_URL)
    httpx_mock.add_response(url=NTFY_URL)
    await notify.notify("episode_ready", "Ep\r\nInjected: x — Café", "body ü")
    req = httpx_mock.get_request()
    assert req.content == "body ü".encode()
    assert req.headers["Title"] == "Ep Injected: x  Cafe"


async def test_no_request_when_url_empty(httpx_mock):
    await notify.notify("episode_ready", "T", "B")
    assert httpx_mock.get_requests() == []


async def test_notify_swallows_errors(db_session, httpx_mock, caplog):
    await _set(db_session, "notify_url", HA_URL)
    httpx_mock.add_exception(httpx.ConnectError("down"))
    await notify.notify("episode_ready", "T", "B")
    httpx_mock.add_response(url=HA_URL, status_code=500)
    await notify.notify("episode_ready", "T", "B")
    assert "secret-hook-id" not in caplog.text


async def test_episode_ready_opt_in(db_session, podcast, httpx_mock):
    await _set(db_session, "notify_url", HA_URL)
    await notify.episode_ready("Ep 1", podcast.id)
    assert httpx_mock.get_requests() == []

    await _set(db_session, "notify_on_ready", "true")
    httpx_mock.add_response(url=HA_URL)
    await notify.episode_ready("Ep 1", podcast.id)
    payload = json.loads(httpx_mock.get_request().content)
    assert payload == {"event": "episode_ready", "title": "Episode ready: Ep 1", "body": "Café Show: Ep 1"}


def _ep(podcast_id, retry_count):
    return SimpleNamespace(
        title="Ep 2",
        podcast_id=podcast_id,
        retry_count=retry_count,
        status="new",
        error_message=None,
        next_retry_at=None,
    )


async def test_episode_failed_final_only_when_budget_exhausted(db_session, podcast, httpx_mock, spawned):
    await _set(db_session, "notify_url", HA_URL)
    pipeline.mark_failed(_ep(podcast.id, 0), "net blip", transient=True)
    assert spawned == []

    pipeline.mark_failed(_ep(podcast.id, len(pipeline.RETRY_DELAYS)), "still down", transient=True)
    pipeline.mark_failed(_ep(podcast.id, 0), "bad audio", transient=False)
    assert len(spawned) == 2

    httpx_mock.add_response(url=HA_URL)
    httpx_mock.add_response(url=HA_URL)
    for c in spawned:
        await c
    payloads = [json.loads(r.content) for r in httpx_mock.get_requests()]
    assert payloads[0] == {
        "event": "episode_failed_final",
        "title": "Episode failed: Ep 2",
        "body": "Café Show: Ep 2\nstill down",
    }
    assert payloads[1]["body"].endswith("bad audio")


async def test_source_failing_fires_once_per_streak(db_session, podcast, httpx_mock, spawned):
    await _set(db_session, "notify_url", HA_URL)
    cfg = SourceConfig(podcast_id=podcast.id, source_type="rss", url="https://example.com/feed", consecutive_failures=1)
    db_session.add(cfg)
    await db_session.commit()

    err = sync.SyncResult(source_id=str(cfg.id), status="error", error="feed down")
    await sync._record(cfg.id, err)  # 1 -> 2
    assert spawned == []
    await sync._record(cfg.id, err)  # 2 -> 3
    assert len(spawned) == 1
    await sync._record(cfg.id, err)  # 3 -> 4
    assert len(spawned) == 1

    httpx_mock.add_response(url=HA_URL)
    await spawned[0]
    payload = json.loads(httpx_mock.get_request().content)
    assert payload == {
        "event": "source_failing",
        "title": "Source failing: Café Show",
        "body": "3 consecutive sync failures. Last error: feed down",
    }
    await db_session.execute(update(SourceConfig).where(SourceConfig.id == cfg.id).values(enabled=False))
    await db_session.commit()


async def test_spawn_keeps_reference_until_done():
    async def noop():
        return None

    notify.spawn(noop())
    assert len(notify._tasks) == 1
    await next(iter(notify._tasks))
    assert notify._tasks == set()


async def test_test_endpoint_and_masking(client, db_session, httpx_mock):
    resp = await client.post("/api/settings/notify/test")
    assert resp.json()["ok"] is False

    resp = await client.put("/api/settings", json={"notify_url": HA_URL, "notify_on_ready": "true"})
    assert resp.status_code == 200
    resp = await client.get("/api/settings")
    data = resp.json()
    assert data["notify_url"] == {"value": "", "is_set": True, "hint": "…k-id"}
    assert data["notify_on_ready"] == "true"
    assert "secret-hook-id" not in resp.text

    httpx_mock.add_response(url=HA_URL)
    resp = await client.post("/api/settings/notify/test")
    assert resp.json() == {"ok": True}
    assert json.loads(httpx_mock.get_request().content)["event"] == "test"

    httpx_mock.add_response(url=HA_URL, status_code=500)
    resp = await client.post("/api/settings/notify/test")
    assert resp.json()["ok"] is False
    assert "secret-hook-id" not in resp.text
