import uuid
from unittest.mock import AsyncMock

import pytest

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.transcript import Transcript, TranscriptChunk
from app.services import rag
from app.services.settings_service import get_embedding_model

DIM = 3072


def _unit(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


class FakeClient:
    def __init__(self):
        self.embed = AsyncMock(return_value=_unit(0))
        self._post = AsyncMock()

    def __call__(self, api_key=None):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeClient()

    async def fake_key(session=None):
        return "test-key"

    monkeypatch.setattr(rag, "OpenRouterClient", client)
    monkeypatch.setattr(rag, "get_api_key", fake_key)
    return client


async def _seed_chunk(db_session, embedding, model, podcast=None):
    if podcast is None:
        podcast = Podcast(id=uuid.uuid4(), title="RAG test")
        db_session.add(podcast)
        await db_session.flush()
    episode = Episode(
        podcast_id=podcast.id, guid=f"g-{uuid.uuid4()}", title="ep", audio_url="https://x/a.mp3", media_type=None
    )
    db_session.add(episode)
    await db_session.flush()
    transcript = Transcript(episode_id=episode.id, full_text="text")
    db_session.add(transcript)
    await db_session.flush()
    db_session.add(
        TranscriptChunk(
            transcript_id=transcript.id,
            chunk_index=0,
            text=f"on topic {len(embedding)}",
            embedding=embedding,
            embedding_model=model,
            embedding_dim=len(embedding),
        )
    )
    await db_session.flush()
    return podcast


async def test_hit_within_threshold_on_null_media_type_is_retrieved(db_session, fake_client):
    model = await get_embedding_model(db_session)
    podcast = await _seed_chunk(db_session, _unit(0), model)

    result = await rag.ask_question(db_session, "question", podcast_ids=[str(podcast.id)])

    assert result["candidate_count"] == 1
    assert [s["snippet"] for s in result["sources"]] == ["on topic 3072"]
    fake_client._post.assert_not_called()


async def test_no_hits_above_threshold_returns_polite_answer_without_llm(db_session, fake_client):
    model = await get_embedding_model(db_session)
    podcast = Podcast(id=uuid.uuid4(), title="RAG test")
    db_session.add(podcast)
    await db_session.flush()
    episode = Episode(podcast_id=podcast.id, guid=f"g-{uuid.uuid4()}", title="ep", audio_url="https://x/a.mp3")
    db_session.add(episode)
    await db_session.flush()
    transcript = Transcript(episode_id=episode.id, full_text="off topic")
    db_session.add(transcript)
    await db_session.flush()
    # Orthogonal to the query vector: cosine distance 1.0, well above the threshold.
    db_session.add(
        TranscriptChunk(
            transcript_id=transcript.id, chunk_index=0, text="off topic", embedding=_unit(1), embedding_model=model
        )
    )
    await db_session.flush()

    result = await rag.ask_question(db_session, "what is the meaning of life?", podcast_ids=[str(podcast.id)])

    assert result["sources"] == []
    assert result["candidate_count"] == 0
    assert result["low_confidence"] is True
    assert "No transcript excerpts cleared the relevance threshold" in result["answer"]
    fake_client.embed.assert_awaited_once()
    fake_client._post.assert_not_called()


async def test_mixed_dimension_corpus_retrieves_only_configured_dim(db_session, fake_client):
    """Review Focus #3: same model, half re-embedded to 2048 dims."""
    from app.models.setting import Setting

    db_session.add(Setting(key="embedding_dimensions", value="2048"))
    await db_session.flush()
    model = await get_embedding_model(db_session)
    podcast = await _seed_chunk(db_session, _unit(0), model)
    unit_2048 = [0.0] * 2048
    unit_2048[0] = 1.0
    await _seed_chunk(db_session, unit_2048, model, podcast=podcast)
    fake_client.embed.return_value = unit_2048

    result = await rag.ask_question(db_session, "question", podcast_ids=[str(podcast.id)])

    assert result["candidate_count"] == 1
    assert [s["snippet"] for s in result["sources"]] == ["on topic 2048"]
