"""Integration tests for GET /api/search (FTS + semantic).

The database, pgvector, and the real searcher logic all execute for real;
only the OpenRouter embed() HTTP boundary is mocked.
"""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk

EMBED_DIM = 3072


async def _seed_ready_episode(
    db_session,
    *,
    text_body: str,
    embedding=None,
    start_time=None,
    model="openai/text-embedding-3-large",
    title="Seed Episode",
):
    podcast = Podcast(id=uuid.uuid4(), title="Seed Podcast")
    db_session.add(podcast)
    await db_session.flush()

    episode = Episode(
        id=uuid.uuid4(),
        podcast_id=podcast.id,
        guid=f"seed-{uuid.uuid4()}",
        title=title,
        audio_url="https://example.com/seed.mp3",
        published_at=datetime(2024, 3, 1, tzinfo=UTC),
        status="ready",
        media_type="podcast",
    )
    db_session.add(episode)
    await db_session.flush()

    transcript = Transcript(
        id=uuid.uuid4(),
        episode_id=episode.id,
        full_text=text_body,
        detected_language="en",
    )
    db_session.add(transcript)
    await db_session.flush()

    if embedding is not None:
        db_session.add(
            TranscriptChunk(
                id=uuid.uuid4(),
                transcript_id=transcript.id,
                chunk_index=0,
                text=text_body,
                start_time=start_time,
                embedding=embedding,
                embedding_model=model,
                embedding_dim=len(embedding),
            )
        )
        await db_session.flush()

    return episode


@pytest.mark.asyncio
async def test_fts_search_finds_seeded_transcript(client, db_session):
    await _seed_ready_episode(db_session, text_body="the quick brown fox jumps over the lazy dog")

    resp = await client.get("/api/search?q=brown&mode=fts&language=simple")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1
    assert any("Seed Episode" == r.get("episode_title") or "title" in r for r in data["results"]) or data["results"]


@pytest.mark.asyncio
async def test_semantic_search_finds_seeded_chunk(client, db_session):
    vector = [0.1] * EMBED_DIM
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    await db_session.flush()
    await _seed_ready_episode(db_session, text_body="a discussion about coffee", embedding=vector)

    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=vector)

        resp = await client.get("/api/search?q=coffee&mode=semantic")

    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1


@pytest.mark.asyncio
async def test_semantic_hit_exposes_chunk_start_time(client, db_session):
    vector = [0.1] * EMBED_DIM
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    await db_session.flush()
    episode = await _seed_ready_episode(
        db_session, text_body="a discussion about coffee", embedding=vector, start_time=42.5
    )

    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=vector)

        resp = await client.get("/api/search?q=coffee&mode=semantic")

    assert resp.status_code == 200
    hit = next(r for r in resp.json()["results"] if r["episode_id"] == str(episode.id))
    assert hit["chunks"][0]["start_time"] == 42.5


@pytest.mark.asyncio
async def test_admin_episode_page_accepts_t_param(client, db_session):
    episode = await _seed_ready_episode(db_session, text_body="hello")
    resp = await client.get(f"/episodes/{episode.id}?t=42")
    assert resp.status_code == 200
    assert "scrollToTimestamp" in resp.text


@pytest.mark.asyncio
async def test_fts_snippet_is_escaped(client, db_session):
    await _seed_ready_episode(db_session, text_body="hello <img src=x onerror=alert(1)> world")
    await db_session.commit()
    s = (await client.get("/api/search", params={"q": "hello", "mode": "fts"})).json()["results"][0]["snippet"]
    assert "<img" not in s and "&lt;img" in s and "<mark>hello</mark>" in s


@pytest.mark.asyncio
async def test_fts_snippet_strips_sentinel_chars(client, db_session):
    await _seed_ready_episode(db_session, text_body="hello \x02stray\x03 \x02 world")
    await db_session.commit()
    s = (await client.get("/api/search", params={"q": "hello", "mode": "fts"})).json()["results"][0]["snippet"]
    assert "\x02" not in s and "\x03" not in s
    assert s.count("<mark>") == s.count("</mark>") == 1
    assert "<mark>hello</mark>" in s


@pytest.mark.asyncio
async def test_fts_matches_words_in_any_order(client, db_session):
    await _seed_ready_episode(db_session, text_body="Vi talte om funding til vores startup i går.")
    r = await client.get("/api/search", params={"q": "startup funding", "mode": "fts"})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 1


@pytest.mark.asyncio
async def test_fts_honours_exclusion(client, db_session):
    await _seed_ready_episode(db_session, text_body="Opskrift på æblekage med reklame.")
    r = await client.get("/api/search", params={"q": "æblekage", "mode": "fts"})
    assert len(r.json()["results"]) == 1
    r = await client.get("/api/search", params={"q": "æblekage -reklame", "mode": "fts"})
    assert r.json()["results"] == []


@pytest.mark.asyncio
async def test_fts_exclusion_of_absent_word_keeps_match(client, db_session):
    await _seed_ready_episode(db_session, text_body="Opskrift på æblekage med reklame.")
    r = await client.get("/api/search", params={"q": "æblekage -kanel", "mode": "fts"})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 1


@pytest.mark.asyncio
async def test_fts_danish_stemming_matches_plural(client, db_session):
    await _seed_ready_episode(db_session, text_body="Opskrift på en god æblekage.")
    r = await client.get("/api/search", params={"q": "æblekager", "mode": "fts"})
    assert len(r.json()["results"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("q", ["!!", "   "])
async def test_fts_punctuation_only_query_returns_empty(client, db_session, q):
    await _seed_ready_episode(db_session, text_body="noget tekst")
    r = await client.get("/api/search", params={"q": q, "mode": "fts"})
    assert r.status_code == 200
    assert r.json()["results"] == []


@pytest.mark.asyncio
async def test_blank_query_returns_empty(client):
    for q in ["   ", "!!"]:
        r = await client.get("/api/search", params={"q": q})
        assert r.status_code == 200 and r.json()["results"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("q", ["!!", "   "])
async def test_blank_query_skips_embed_call(client, db_session, q):
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    await db_session.flush()
    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=[0.1] * EMBED_DIM)
        r = await client.get("/api/search", params={"q": q, "nq": q})
    assert r.status_code == 200 and r.json()["results"] == []
    instance.embed.assert_not_called()


@pytest.mark.asyncio
async def test_auto_mode_fuses_both_sides_as_hybrid(client, db_session):
    vector = [0.1] * EMBED_DIM
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    await db_session.flush()
    episode = await _seed_ready_episode(
        db_session, text_body="a discussion about coffee", embedding=vector, start_time=7.0
    )
    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=vector)
        r = await client.get("/api/search", params={"q": "coffee"})
    hit = r.json()["results"][0]
    assert hit["episode_id"] == str(episode.id)
    assert hit["type"] == "hybrid"
    assert "<mark>" in hit["snippet"]
    assert hit["chunks"][0]["start_time"] == 7.0
    assert "rrf_score" in hit


def _patch_reranker():
    mock = AsyncMock(
        side_effect=lambda client, model, query, items: [{**i, "rerank_score": 1.0} for i in reversed(items)]
    )
    return patch("app.services.hybrid.rerank", mock), mock


@pytest.mark.asyncio
async def test_admin_search_reranks_when_model_set(client, db_session):
    db_session.add_all(
        [Setting(key="openrouter_api_key", value="test-key"), Setting(key="rerank_model", value="x/flash")]
    )
    await db_session.flush()
    await _seed_ready_episode(db_session, text_body="coffee beans roasting")
    await _seed_ready_episode(db_session, text_body="coffee brewing")
    ctx, mock = _patch_reranker()
    with ctx:
        r = await client.get("/api/search", params={"q": "coffee", "mode": "fts", "language": "simple"})
    data = r.json()
    assert data["reranked"] is True
    assert mock.await_args.args[1] == "x/flash"
    assert all(i["rerank_score"] == 1.0 for i in data["results"])


@pytest.mark.asyncio
async def test_admin_search_not_reranked_without_model(client, db_session):
    await _seed_ready_episode(db_session, text_body="coffee beans roasting")
    await _seed_ready_episode(db_session, text_body="coffee brewing")
    ctx, mock = _patch_reranker()
    with ctx:
        r = await client.get("/api/search", params={"q": "coffee", "mode": "fts", "language": "simple"})
    assert r.json()["reranked"] is False
    mock.assert_not_called()


@pytest.mark.asyncio
async def test_rerank_not_called_with_single_result(client, db_session):
    db_session.add_all(
        [Setting(key="openrouter_api_key", value="test-key"), Setting(key="rerank_model", value="x/flash")]
    )
    await db_session.flush()
    await _seed_ready_episode(db_session, text_body="coffee beans roasting")
    ctx, mock = _patch_reranker()
    with ctx:
        r = await client.get("/api/search", params={"q": "coffee", "mode": "fts", "language": "simple"})
    assert r.json()["total"] == 1 and r.json()["reranked"] is False
    mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("new_model", "explicit_dims"),
    [("qwen/qwen3-embedding-8b", False), ("openai/text-embedding-3-large", True)],
    ids=["new-model", "same-model-new-dims"],
)
async def test_semantic_ignores_chunks_of_other_dimension(client, db_session, new_model, explicit_dims):
    """Review Focus #3: a half-migrated corpus never raises a dimension mismatch."""
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    db_session.add(Setting(key="embedding_model", value=new_model))
    if explicit_dims:
        db_session.add(Setting(key="embedding_dimensions", value="2048"))
    await db_session.flush()
    await _seed_ready_episode(
        db_session, text_body="old coffee", embedding=[0.1] * 3072, model="openai/text-embedding-3-large", title="Old"
    )
    new = await _seed_ready_episode(
        db_session, text_body="new coffee", embedding=[0.1] * 2048, model=new_model, title="New"
    )

    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=[0.1] * 2048)

        resp = await client.get("/api/search?q=coffee&mode=semantic")

    assert resp.status_code == 200
    assert [r["episode_id"] for r in resp.json()["results"]] == [str(new.id)]


@pytest.mark.asyncio
async def test_semantic_search_survives_rejected_scan_settings(client, db_session, monkeypatch):
    """An old pgvector without hnsw.iterative_scan must not break search."""
    from app.services import searcher

    real_set_local = searcher._set_local
    results = []

    async def bogus_set_local(session, name, value):
        ok = await real_set_local(session, "hnsw.no_such_setting", value)
        results.append(ok)
        return ok

    monkeypatch.setattr(searcher, "_set_local", bogus_set_local)
    vector = [0.1] * EMBED_DIM
    db_session.add(Setting(key="openrouter_api_key", value="test-key"))
    await db_session.flush()
    episode = await _seed_ready_episode(db_session, text_body="a discussion about coffee", embedding=vector)

    with patch("app.services.searcher.OpenRouterClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=None)
        instance.embed = AsyncMock(return_value=vector)

        resp = await client.get("/api/search?q=coffee&mode=semantic")

    assert resp.status_code == 200
    assert results and not any(results)
    assert str(episode.id) in [r["episode_id"] for r in resp.json()["results"]]


@pytest.mark.asyncio
async def test_rerank_skipped_when_budget_reached(client, db_session):
    db_session.add_all(
        [
            Setting(key="openrouter_api_key", value="test-key"),
            Setting(key="rerank_model", value="x/flash"),
        ]
    )
    await db_session.flush()
    await _seed_ready_episode(db_session, text_body="coffee beans roasting")
    await _seed_ready_episode(db_session, text_body="coffee brewing")
    ctx, mock = _patch_reranker()
    with ctx, patch("app.services.costs.budget_reached", AsyncMock(return_value=True)):
        r = await client.get("/api/search", params={"q": "coffee", "mode": "fts", "language": "simple"})
    assert r.json()["reranked"] is False
    assert r.json()["total"] == 2
    mock.assert_not_called()
