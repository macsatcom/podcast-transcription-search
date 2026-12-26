"""A 2048-dim config works end to end next to legacy 3072-dim data (Review Focus #3)."""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from sqlalchemy import delete, func, select

import app.services.clustering as clustering
from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.topic import EpisodeTopic, TopicCluster
from app.models.transcript import Transcript, TranscriptChunk
from app.services import embedder, pipeline
from app.services.setting_keys import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

QWEN = "qwen/qwen3-embedding-8b"


def _axis(dim: int, axis: int, noise: float = 0.0, rng=None) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    vec[axis] = 1.0
    if noise:
        vec += rng.normal(0.0, noise, size=dim).astype(np.float32)
    return (vec / np.linalg.norm(vec)).tolist()


def _fake_client(cls):
    instance = cls.return_value
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=None)
    return instance


async def _episode(db_session, podcast, chunks: list[tuple[list[float], str]], status="ready") -> Episode:
    episode = Episode(
        id=uuid.uuid4(),
        podcast_id=podcast.id,
        guid=f"dims-{uuid.uuid4()}",
        title="Dims Episode",
        audio_url="https://example.com/d.mp3",
        published_at=datetime(2024, 1, 1, tzinfo=UTC),
        status=status,
    )
    db_session.add(episode)
    await db_session.flush()
    if chunks:
        transcript = Transcript(id=uuid.uuid4(), episode_id=episode.id, full_text="text")
        db_session.add(transcript)
        await db_session.flush()
        for i, (vec, model) in enumerate(chunks):
            db_session.add(
                TranscriptChunk(
                    transcript_id=transcript.id,
                    chunk_index=i,
                    text=f"chunk {len(vec)} {i}",
                    embedding=vec,
                    embedding_model=model,
                    embedding_dim=len(vec),
                )
            )
        await db_session.flush()
    return episode


@pytest.fixture
async def committed(db_session):
    """Committed podcast + 2048 config for code paths that open their own sessions."""
    await db_session.execute(delete(Setting).where(Setting.key.in_([EMBEDDING_MODEL, EMBEDDING_DIMENSIONS])))
    db_session.add(Setting(key=EMBEDDING_MODEL, value=DEFAULT_EMBEDDING_MODEL))
    db_session.add(Setting(key=EMBEDDING_DIMENSIONS, value="2048"))
    podcast = Podcast(id=uuid.uuid4(), title="Dims Podcast")
    db_session.add(podcast)
    await db_session.commit()
    pid = podcast.id
    yield podcast
    await db_session.rollback()
    # The topic-create route commits through this session, so clean up everything.
    await db_session.execute(delete(TopicCluster).where(TopicCluster.label.in_(["Dims Topic", "Kaffe"])))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.execute(delete(Setting).where(Setting.key.in_([EMBEDDING_MODEL, EMBEDDING_DIMENSIONS])))
    await db_session.commit()


async def test_pipeline_indexes_episode_under_2048_config(db_session, committed, tmp_path, monkeypatch):
    episode_id = (await _episode(db_session, committed, [], status="new")).id
    await db_session.commit()

    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr(embedder, "get_api_key", fake_key)
    monkeypatch.setattr("app.services.notify.spawn", lambda coro: coro.close())
    with (
        patch.object(pipeline, "RSSSourceAdapter") as adapter_cls,
        patch.object(pipeline, "transcribe_audio", new_callable=AsyncMock) as transcribe,
        patch.object(pipeline, "generate_summary", new_callable=AsyncMock) as summarize,
        patch("app.services.embedder.OpenRouterClient") as client_cls,
    ):
        adapter_cls.return_value.fetch_audio = AsyncMock(return_value=tmp_path / "missing.bin")
        transcribe.return_value = (" ".join(f"ord{i}" for i in range(600)), [], "whisper", 0.0)
        summarize.return_value = ("summary", 0.0)
        client = _fake_client(client_cls)
        client.embed_batch_with_cost = AsyncMock(side_effect=lambda m, batch, d: ([[0.1] * d for _ in batch], 0.01))

        await pipeline.process_episode(episode_id)

    assert await db_session.scalar(select(Episode.status).where(Episode.id == episode_id)) == "ready"
    rows = (
        await db_session.execute(
            select(TranscriptChunk.embedding_dim)
            .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
            .where(Transcript.episode_id == episode_id)
        )
    ).scalars()
    dims = list(rows)
    assert dims and set(dims) == {2048}
    client.embed_batch_with_cost.assert_awaited()
    assert client.embed_batch_with_cost.await_args.args[2] == 2048


async def test_topic_create_under_2048_with_mixed_corpus(client, db_session, committed, monkeypatch):
    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr("app.routers.api_insights.get_api_key", fake_key)
    podcast = committed
    m = DEFAULT_EMBEDDING_MODEL
    legacy = await _episode(db_session, podcast, [(_axis(3072, 0), m)])
    # Half-migrated episode: one chunk at each dimension.
    mixed = await _episode(db_session, podcast, [(_axis(3072, 0), m), (_axis(2048, 0), m)])
    migrated = await _episode(db_session, podcast, [(_axis(2048, 0), m)])
    other_model = await _episode(db_session, podcast, [(_axis(2048, 0), QWEN)])

    with patch("app.routers.api_insights.OpenRouterClient") as cls:
        _fake_client(cls).embed = AsyncMock(return_value=_axis(2048, 0))
        resp = await client.post("/api/insights/topics/create", json={"label": "Kaffe"})

    assert resp.status_code == 200
    topic_id = uuid.UUID(resp.json()["id"])
    assigned = set(
        (await db_session.execute(select(EpisodeTopic.episode_id).where(EpisodeTopic.topic_id == topic_id))).scalars()
    )
    assert assigned == {mixed.id, migrated.id}
    assert legacy.id not in assigned and other_model.id not in assigned


async def test_clustering_under_2048_with_mixed_corpus(db_session, committed, monkeypatch):
    async def fake_label(session, representatives):
        return "Dims Topic"

    monkeypatch.setattr(clustering, "_generate_label", fake_label)
    rng = np.random.default_rng(3)
    m = DEFAULT_EMBEDDING_MODEL
    for axis in (0, 1):
        for _ in range(3):
            chunks = [(_axis(2048, axis, 0.01, rng), m) for _ in range(3)]
            chunks.append((_axis(3072, 5, 0.01, rng), m))  # leftover legacy chunk
            await _episode(db_session, committed, chunks)
    for _ in range(3):  # legacy-only episodes must be ignored
        await _episode(db_session, committed, [(_axis(3072, 2, 0.01, rng), m)])
    await db_session.commit()

    await clustering.run_clustering()

    topics = (await db_session.execute(select(TopicCluster).where(TopicCluster.source == "auto"))).scalars().all()
    assert len(topics) == 2
    for topic in topics:
        assert len(topic.embedding) == 2048
        assert all(r["text"].startswith("chunk 2048") for r in topic.representative_chunks)


async def test_pipeline_rejects_wrong_length_vectors_before_insert(db_session, committed, tmp_path, monkeypatch):
    episode_id = (await _episode(db_session, committed, [], status="new")).id
    await db_session.commit()

    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr(embedder, "get_api_key", fake_key)
    monkeypatch.setattr("app.services.notify.spawn", lambda coro: coro.close())
    try:
        with (
            patch.object(pipeline, "RSSSourceAdapter") as adapter_cls,
            patch.object(pipeline, "transcribe_audio", new_callable=AsyncMock) as transcribe,
            patch.object(pipeline, "generate_summary", new_callable=AsyncMock) as summarize,
            patch("app.services.embedder.OpenRouterClient") as client_cls,
        ):
            adapter_cls.return_value.fetch_audio = AsyncMock(return_value=tmp_path / "missing.bin")
            transcribe.return_value = (" ".join(f"ord{i}" for i in range(600)), [], "whisper", 0.0)
            summarize.return_value = ("summary", 0.0)
            # Provider ignores `dimensions` and returns its native size.
            _fake_client(client_cls).embed_batch_with_cost = AsyncMock(
                side_effect=lambda m, batch, d: ([[0.1] * 3072 for _ in batch], 0.01)
            )

            await pipeline.process_episode(episode_id)

        status, error = (
            await db_session.execute(select(Episode.status, Episode.error_message).where(Episode.id == episode_id))
        ).one()
        assert status == "error"
        assert "expected 2048" in error
        chunks = await db_session.scalar(
            select(func.count())
            .select_from(TranscriptChunk)
            .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
            .where(Transcript.episode_id == episode_id)
        )
        assert chunks == 0
        embed_cost = await db_session.scalar(
            select(func.sum(CostEvent.amount)).where(CostEvent.episode_id == episode_id, CostEvent.stage == "embed")
        )
        assert embed_cost == pytest.approx(0.01)
    finally:
        await db_session.execute(delete(CostEvent).where(CostEvent.episode_id == episode_id))
        await db_session.commit()


async def test_topic_create_rejects_wrong_length_embedding(client, db_session, committed, monkeypatch):
    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr("app.routers.api_insights.get_api_key", fake_key)
    with patch("app.routers.api_insights.OpenRouterClient") as cls:
        _fake_client(cls).embed = AsyncMock(return_value=[0.1] * 3072)
        resp = await client.post("/api/insights/topics/create", json={"label": "Kaffe"})

    assert resp.status_code == 502
    assert "expected 2048" in resp.json()["detail"]
    assert (
        await db_session.scalar(select(func.count()).select_from(TopicCluster).where(TopicCluster.label == "Kaffe"))
        == 0
    )
