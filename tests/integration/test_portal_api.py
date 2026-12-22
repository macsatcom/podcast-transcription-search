"""Portal app exposes only a read-only API, scoped server-side to the portal's podcasts."""

import random
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.database import get_db
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.portal import Portal
from app.models.topic import EpisodeTopic, TopicCluster
from app.models.transcript import Transcript, TranscriptChunk
from app.routers.portal_api import scope_podcast_ids

UUID = "00000000-0000-0000-0000-000000000001"

ADMIN_ROUTES = [
    ("post", "/api/episodes/process-all-pending"),
    ("post", "/api/episodes/process-batch"),
    ("post", "/api/episodes/reset-truncated"),
    ("post", f"/api/episodes/{UUID}/reset"),
    ("post", f"/api/episodes/{UUID}/process"),
    ("get", "/api/episodes/quality-stats"),
    ("get", f"/api/episodes/{UUID}/export?format=txt"),
    ("post", "/api/insights/clusters/refresh"),
    ("post", "/api/insights/topics/create"),
    ("delete", f"/api/insights/topics/{UUID}"),
    ("get", "/api/settings"),
    ("get", "/api/costs"),
    ("get", "/api/settings/reembed/status"),
    ("get", "/api/settings/reembed/estimate"),
    ("post", "/api/settings/reembed/start"),
    ("post", "/api/settings/reembed/finish"),
    ("post", "/api/settings/reembed/cancel"),
    ("get", "/api/saved-searches"),
    ("post", "/api/saved-searches"),
    ("delete", f"/api/saved-searches/{UUID}"),
    ("post", "/api/queue/remove"),
    ("post", "/api/queue/clear"),
]


def test_scope_podcast_ids_rules():
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    assert scope_podcast_ids([], None) is None
    assert scope_podcast_ids([], [a]) == [a]
    assert scope_podcast_ids([a], None) == [a]
    assert scope_podcast_ids([a, b], [b]) == [b]
    assert scope_podcast_ids([a], [b]) == []


async def _seed_podcast(db, title, text_body):
    podcast = Podcast(id=uuid.uuid4(), title=title)
    db.add(podcast)
    await db.flush()
    episode = Episode(
        id=uuid.uuid4(),
        podcast_id=podcast.id,
        guid=f"g-{uuid.uuid4()}",
        title=f"{title} episode",
        audio_url="https://example.com/a.mp3",
        published_at=datetime(2024, 3, 1, tzinfo=UTC),
        status="ready",
        media_type="podcast",
    )
    db.add(episode)
    await db.flush()
    transcript = Transcript(id=uuid.uuid4(), episode_id=episode.id, full_text=text_body, detected_language="en")
    db.add(transcript)
    await db.flush()
    db.add(TranscriptChunk(id=uuid.uuid4(), transcript_id=transcript.id, chunk_index=0, text=text_body))
    await db.flush()
    return podcast, episode


@pytest_asyncio.fixture
async def seeded_A_and_B(db_session):
    pa, ea = await _seed_podcast(db_session, "Pod A", "a shared word appears here")
    pb, eb = await _seed_podcast(db_session, "Pod B", "another shared word appears there")
    topic = TopicCluster(label="shared topic", source="manual")
    db_session.add(topic)
    await db_session.flush()
    db_session.add_all(
        [
            EpisodeTopic(topic_id=topic.id, episode_id=ea.id, score=0.9),
            EpisodeTopic(topic_id=topic.id, episode_id=eb.id, score=0.8),
        ]
    )
    await db_session.flush()
    return {"A": pa, "B": pb, "EA": ea, "EB": eb, "topic": topic}


async def _portal_client(db_session, monkeypatch, tmp_path, podcast_ids):
    portal = Portal(
        id=uuid.uuid4(),
        title="Test Portal",
        slug=f"p-{uuid.uuid4().hex[:8]}",
        port=random.randint(20000, 60000),
        podcast_ids=podcast_ids,
    )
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


@pytest_asyncio.fixture
async def portal_client(db_session, monkeypatch, tmp_path):
    async with await _portal_client(db_session, monkeypatch, tmp_path, []) as c:
        yield c


@pytest_asyncio.fixture
async def portal_client_scoped_to_A(db_session, monkeypatch, tmp_path, seeded_A_and_B):
    async with await _portal_client(db_session, monkeypatch, tmp_path, [str(seeded_A_and_B["A"].id)]) as c:
        yield c


@pytest_asyncio.fixture
async def portal_client_unscoped(db_session, monkeypatch, tmp_path, seeded_A_and_B):
    async with await _portal_client(db_session, monkeypatch, tmp_path, []) as c:
        yield c


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
async def test_admin_routes_absent_on_portal(portal_client, method, path):
    with patch("app.routers.api_episodes.episode_queue") as q, patch("app.routers.api_insights.run_clustering"):
        q.enqueue = AsyncMock()
        r = await getattr(portal_client, method)(path)
    assert r.status_code in (404, 405, 422)


async def test_portal_search_ignores_out_of_scope_podcast(portal_client_scoped_to_A, seeded_A_and_B):
    r = await portal_client_scoped_to_A.get(
        "/api/search",
        params={"q": "shared word", "podcast_ids": str(seeded_A_and_B["B"].id), "mode": "fts", "language": "simple"},
    )
    assert r.status_code == 200
    assert r.json()["results"] == []

    r = await portal_client_scoped_to_A.get(
        "/api/search", params={"q": "shared word", "mode": "fts", "language": "simple"}
    )
    ids = {x["episode_id"] for x in r.json()["results"]}
    assert ids == {str(seeded_A_and_B["EA"].id)}


async def test_portal_episode_list_scoped(portal_client_scoped_to_A, seeded_A_and_B):
    r = await portal_client_scoped_to_A.get(
        "/api/episodes", params={"status": "ready", "podcast_ids": str(seeded_A_and_B["B"].id)}
    )
    assert r.status_code == 200
    assert r.json() == []
    r = await portal_client_scoped_to_A.get("/api/episodes", params={"status": "ready", "limit": 500})
    ids = {e["id"] for e in r.json()}
    assert str(seeded_A_and_B["EA"].id) in ids
    assert str(seeded_A_and_B["EB"].id) not in ids


async def test_portal_episode_detail_out_of_scope_is_404(portal_client_scoped_to_A, seeded_A_and_B):
    c = portal_client_scoped_to_A
    assert (await c.get(f"/api/episodes/{seeded_A_and_B['EB'].id}")).status_code == 404
    assert (await c.get(f"/api/episodes/{seeded_A_and_B['EB'].id}/chunks")).status_code == 404
    assert (await c.get(f"/api/episodes/{seeded_A_and_B['EA'].id}")).status_code == 200
    chunks = await c.get(f"/api/episodes/{seeded_A_and_B['EA'].id}/chunks")
    assert chunks.status_code == 200
    assert len(chunks.json()) == 1


async def test_portal_topics_scoped(portal_client_scoped_to_A, seeded_A_and_B):
    c = portal_client_scoped_to_A
    topics = (await c.get("/api/insights/topics")).json()
    t = next(x for x in topics if x["id"] == str(seeded_A_and_B["topic"].id))
    assert t["episode_count"] == 1
    eps = (await c.get(f"/api/insights/topics/{seeded_A_and_B['topic'].id}/episodes")).json()
    assert [e["id"] for e in eps] == [str(seeded_A_and_B["EA"].id)]


async def test_portal_rag_scoped(portal_client_scoped_to_A, seeded_A_and_B):
    with patch("app.routers.portal_api.ask_question", new=AsyncMock(return_value={"answer": "x"})) as ask:
        r = await portal_client_scoped_to_A.post(
            "/api/insights/rag", json={"question": "hi", "podcast_ids": [str(seeded_A_and_B["B"].id)]}
        )
        assert r.status_code == 200
        ask.assert_not_called()
        await portal_client_scoped_to_A.post("/api/insights/rag", json={"question": "hi"})
        assert ask.call_args.kwargs["podcast_ids"] == [str(seeded_A_and_B["A"].id)]


async def test_empty_portal_scope_sees_everything(portal_client_unscoped, seeded_A_and_B):
    r = await portal_client_unscoped.get(
        "/api/search", params={"q": "shared word", "mode": "fts", "language": "simple"}
    )
    ids = {x["episode_id"] for x in r.json()["results"]}
    assert {str(seeded_A_and_B["EA"].id), str(seeded_A_and_B["EB"].id)} <= ids
    assert (await portal_client_unscoped.get(f"/api/episodes/{seeded_A_and_B['EB'].id}")).status_code == 200


ADMIN_FIELDS = {
    "error_message",
    "cost",
    "model_used",
    "abs_item_id",
    "abs_episode_id",
    "status",
    "queued",
    "queue_hold_at",
}


async def test_portal_episode_responses_have_only_public_fields(portal_client_scoped_to_A, seeded_A_and_B):
    c = portal_client_scoped_to_A
    listed = (await c.get("/api/episodes", params={"status": "ready"})).json()
    assert listed
    for item in listed:
        assert not ADMIN_FIELDS & item.keys()
    detail = (await c.get(f"/api/episodes/{seeded_A_and_B['EA'].id}")).json()
    assert not ADMIN_FIELDS & detail.keys()
    assert detail["transcript"]["full_text"]


async def test_portal_hides_non_ready_episodes(portal_client_scoped_to_A, seeded_A_and_B, db_session):
    failed = Episode(
        id=uuid.uuid4(),
        podcast_id=seeded_A_and_B["A"].id,
        guid=f"g-{uuid.uuid4()}",
        title="failed one",
        audio_url="https://example.com/f.mp3",
        status="error",
        error_message="secret upstream error /etc/path",
        media_type="podcast",
    )
    db_session.add(failed)
    await db_session.flush()
    c = portal_client_scoped_to_A
    listed = (await c.get("/api/episodes", params={"status": "failed"})).json()
    assert str(failed.id) not in {e["id"] for e in listed}
    assert (await c.get(f"/api/episodes/{failed.id}")).status_code == 404
    assert (await c.get(f"/api/episodes/{failed.id}/chunks")).status_code == 404
    multi = (await c.get("/api/episodes", params={"status": "error,unavailable"})).json()
    assert str(failed.id) not in {e["id"] for e in multi}
    assert str(seeded_A_and_B["EA"].id) in {e["id"] for e in multi}  # still the ready-only list


@pytest.fixture
def mock_rag():
    with patch("app.routers.portal_api.ask_question", new=AsyncMock(return_value={"answer": "x"})) as ask:
        yield ask


async def test_portal_rag_rate_limited(portal_client, mock_rag):
    for _ in range(10):
        r = await portal_client.post("/api/insights/rag", json={"question": "hi"})
        assert r.status_code == 200
    r = await portal_client.post("/api/insights/rag", json={"question": "hi"})
    assert r.status_code == 429


async def test_portal_search_rate_limited(portal_client):
    with patch("app.routers.portal_api.run_search", new=AsyncMock(return_value={"results": []})):
        for _ in range(60):
            r = await portal_client.get("/api/search", params={"q": "x"})
            assert r.status_code == 200
        r = await portal_client.get("/api/search", params={"q": "x"})
    assert r.status_code == 429


async def test_portal_search_rate_limit_is_per_forwarded_client_when_proxy_trusted(portal_client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    a = {"X-Forwarded-For": "203.0.113.7"}
    b = {"X-Forwarded-For": "203.0.113.7, 203.0.113.8"}
    with patch("app.routers.portal_api.run_search", new=AsyncMock(return_value={"results": []})):
        for _ in range(60):
            assert (await portal_client.get("/api/search", params={"q": "x"}, headers=a)).status_code == 200
        assert (await portal_client.get("/api/search", params={"q": "x"}, headers=a)).status_code == 429
        assert (await portal_client.get("/api/search", params={"q": "x"}, headers=b)).status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_portal_has_no_api_docs(portal_client, path):
    assert (await portal_client.get(path)).status_code == 404


async def test_portal_topic_episodes_exclude_non_ready(portal_client_scoped_to_A, seeded_A_and_B, db_session):
    reset = Episode(
        id=uuid.uuid4(),
        podcast_id=seeded_A_and_B["A"].id,
        guid=f"g-{uuid.uuid4()}",
        title="reset one",
        audio_url="https://example.com/r.mp3",
        status="new",
        media_type="podcast",
    )
    db_session.add(reset)
    await db_session.flush()
    db_session.add(EpisodeTopic(topic_id=seeded_A_and_B["topic"].id, episode_id=reset.id, score=0.95))
    await db_session.flush()
    eps = (await portal_client_scoped_to_A.get(f"/api/insights/topics/{seeded_A_and_B['topic'].id}/episodes")).json()
    assert [e["id"] for e in eps] == [str(seeded_A_and_B["EA"].id)]


@pytest.mark.asyncio
async def test_portal_search_excludes_non_ready_episodes(client, db_session, monkeypatch, tmp_path):
    _, episode = await _seed_podcast(db_session, "Pod Err", "zanzibarword appears here")
    episode.status = "error"
    await db_session.flush()
    params = {"q": "zanzibarword", "mode": "fts"}
    admin = (await client.get("/api/search", params=params)).json()["results"]
    assert [r["episode_id"] for r in admin] == [str(episode.id)]
    async with await _portal_client(db_session, monkeypatch, tmp_path, []) as portal:
        r = await portal.get("/api/search", params=params)
    assert r.status_code == 200 and r.json()["results"] == []


@pytest.mark.parametrize("portal_flag,expected", [(None, False), ("false", False), ("true", True)])
async def test_portal_rerank_is_opt_in(portal_client_unscoped, db_session, portal_flag, expected):
    from app.models.setting import Setting

    db_session.add_all([Setting(key="openrouter_api_key", value="k"), Setting(key="rerank_model", value="x/flash")])
    if portal_flag is not None:
        db_session.add(Setting(key="rerank_portal", value=portal_flag))
    await db_session.flush()
    mock = AsyncMock(side_effect=lambda client, model, query, items: list(items))
    with patch("app.services.hybrid.rerank", mock):
        r = await portal_client_unscoped.get("/api/search", params={"q": "shared", "mode": "fts", "language": "simple"})
    assert r.status_code == 200 and r.json()["total"] == 2
    assert r.json()["reranked"] is expected
    assert mock.called is expected


async def test_portal_skips_rerank_when_slots_busy_but_admin_still_reranks(portal_client_unscoped, client, db_session):
    from app.models.setting import Setting
    from app.services import hybrid

    db_session.add_all(
        [
            Setting(key="openrouter_api_key", value="k"),
            Setting(key="rerank_model", value="x/flash"),
            Setting(key="rerank_portal", value="true"),
        ]
    )
    await db_session.flush()
    mock = AsyncMock(side_effect=lambda client, model, query, items: list(items))
    params = {"q": "shared", "mode": "fts", "language": "simple"}
    with patch("app.services.hybrid.rerank", mock):
        for _ in range(hybrid.PORTAL_RERANK_CONCURRENCY):
            await hybrid._portal_rerank_slots.acquire()
        try:
            portal = await portal_client_unscoped.get("/api/search", params=params)
            assert portal.json()["reranked"] is False
            mock.assert_not_called()
            admin = await client.get("/api/search", params=params)
            assert admin.json()["reranked"] is True
            mock.assert_called_once()
        finally:
            for _ in range(hybrid.PORTAL_RERANK_CONCURRENCY):
                hybrid._portal_rerank_slots.release()


async def test_portal_skips_rerank_when_budget_reached(portal_client_unscoped, db_session):
    from app.models.setting import Setting

    db_session.add_all(
        [
            Setting(key="openrouter_api_key", value="k"),
            Setting(key="rerank_model", value="x/flash"),
            Setting(key="rerank_portal", value="true"),
        ]
    )
    await db_session.flush()
    mock = AsyncMock(side_effect=lambda client, model, query, items: list(items))
    params = {"q": "shared", "mode": "fts", "language": "simple"}
    with (
        patch("app.services.hybrid.rerank", mock),
        patch("app.services.costs.budget_reached", AsyncMock(return_value=True)),
    ):
        r = await portal_client_unscoped.get("/api/search", params=params)
    assert r.status_code == 200 and r.json()["total"] == 2
    assert r.json()["reranked"] is False
    mock.assert_not_called()
