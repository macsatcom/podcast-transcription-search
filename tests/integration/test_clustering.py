import uuid
from datetime import UTC, datetime

import numpy as np
import pytest
from sqlalchemy import delete, func, select

import app.services.clustering as clustering
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.topic import EpisodeTopic, TopicCluster
from app.models.transcript import Transcript, TranscriptChunk
from app.services.embedder import DEFAULT_EMBEDDING_MODEL


def test_compute_clusters_uses_brute_algorithm(monkeypatch):
    captured_kwargs = {}

    class FakeHDBSCAN:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def fit_predict(self, matrix):
            return np.full(matrix.shape[0], -1, dtype=np.int64)

    monkeypatch.setattr(clustering, "HDBSCAN", FakeHDBSCAN)

    matrix = np.array(
        [[0.1, 0.2], [0.2, 0.3], [0.9, 0.1]],
        dtype=np.float32,
    )

    labels = clustering.compute_clusters(matrix, min_size=3)

    assert captured_kwargs["algorithm"] == "brute"
    assert isinstance(labels, np.ndarray)
    assert labels.shape == (matrix.shape[0],)


@pytest.mark.asyncio
async def test_run_clustering_skips_when_already_running(monkeypatch):
    called = {"compute": False}

    def fake_compute(matrix, min_size):
        called["compute"] = True
        return np.full(matrix.shape[0], -1, dtype=np.int64)

    monkeypatch.setattr(clustering, "compute_clusters", fake_compute)

    await clustering._clustering_lock.acquire()
    try:
        assert clustering.is_clustering_running() is True
        await clustering.run_clustering()
        assert called["compute"] is False
    finally:
        clustering._clustering_lock.release()

    assert clustering.is_clustering_running() is False


@pytest.mark.asyncio
async def test_refresh_endpoint_is_fire_and_forget(client, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import app.routers.api_insights as api_insights

    observed = {"inline_awaited": False}
    scheduled = {"count": 0, "coro": None}

    async def fake_run():
        observed["inline_awaited"] = True
        await asyncio.sleep(0)

    def fake_create_task(coro):
        scheduled["count"] += 1
        scheduled["coro"] = coro
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    monkeypatch.setattr(api_insights, "run_clustering", fake_run)
    monkeypatch.setattr(api_insights, "asyncio", SimpleNamespace(create_task=fake_create_task))

    response = await client.post("/api/insights/clusters/refresh")

    try:
        assert response.status_code == 200
        assert response.json() == {"status": "started"}
        assert scheduled["count"] == 1
        assert scheduled["coro"] is not None
        assert observed["inline_awaited"] is False
    finally:
        if scheduled["coro"] is not None:
            scheduled["coro"].close()


@pytest.mark.asyncio
async def test_refresh_endpoint_reports_already_running(client, monkeypatch):
    import app.routers.api_insights as api_insights

    monkeypatch.setattr(api_insights, "is_clustering_running", lambda: True)

    calls = {"n": 0}

    async def fake_run():
        calls["n"] += 1

    monkeypatch.setattr(api_insights, "run_clustering", fake_run)

    response = await client.post("/api/insights/clusters/refresh")

    assert response.status_code == 200
    assert response.json() == {"status": "already_running"}
    assert calls["n"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_model", [DEFAULT_EMBEDDING_MODEL, ""], ids=["explicit", "empty"])
async def test_run_clustering_persists_topics(db_session, monkeypatch, configured_model):
    async def fake_generate_label(session, representatives):
        return "Test Topic"

    monkeypatch.setattr(clustering, "_generate_label", fake_generate_label)

    model_setting = await db_session.get(Setting, "embedding_model")
    setting_preexisted = model_setting is not None
    previous_setting_value = model_setting.value if model_setting else None
    if model_setting is None:
        db_session.add(Setting(key="embedding_model", value=configured_model))
    else:
        model_setting.value = configured_model

    podcast = Podcast(id=uuid.uuid4(), title="Cluster Podcast")
    db_session.add(podcast)
    await db_session.flush()

    # Clustering is per-episode, so the corpus needs several episodes per topic.
    dim = 3072
    rng = np.random.default_rng(1)
    episode_ids: list[uuid.UUID] = []
    for axis in (0, 1):
        for _ in range(3):
            episode = Episode(
                id=uuid.uuid4(),
                podcast_id=podcast.id,
                guid=f"cl-{uuid.uuid4()}",
                title="Cluster Episode",
                audio_url="https://example.com/cl.mp3",
                published_at=datetime(2024, 1, 1, tzinfo=UTC),
                status="ready",
            )
            db_session.add(episode)
            await db_session.flush()
            episode_ids.append(episode.id)
            transcript = Transcript(
                id=uuid.uuid4(),
                episode_id=episode.id,
                full_text="text",
                detected_language="en",
            )
            db_session.add(transcript)
            await db_session.flush()
            for chunk_index in range(4):
                vec = np.zeros(dim, dtype=np.float32)
                vec[axis] = 1.0
                vec += rng.normal(0.0, 0.01, size=dim).astype(np.float32)
                vec = vec / np.linalg.norm(vec)
                db_session.add(
                    TranscriptChunk(
                        id=uuid.uuid4(),
                        transcript_id=transcript.id,
                        chunk_index=chunk_index,
                        text=f"chunk {chunk_index}",
                        embedding=vec.tolist(),
                        embedding_model=DEFAULT_EMBEDDING_MODEL,
                        start_time=float(chunk_index),
                        end_time=float(chunk_index) + 1.0,
                    )
                )

    await db_session.commit()

    baseline_episode_topic_count = await db_session.scalar(
        select(func.count()).select_from(EpisodeTopic).where(EpisodeTopic.episode_id.in_(episode_ids))
    )
    baseline_episode_topic_count = baseline_episode_topic_count or 0

    created_topic_ids: list[uuid.UUID] = []
    try:
        await clustering.run_clustering()

        created_topic_ids = (
            (await db_session.execute(select(EpisodeTopic.topic_id).where(EpisodeTopic.episode_id.in_(episode_ids))))
            .scalars()
            .all()
        )

        auto_topic_count_after = await db_session.scalar(
            select(func.count())
            .select_from(TopicCluster)
            .where(TopicCluster.id.in_(created_topic_ids), TopicCluster.source == "auto")
        )
        episode_topic_count_after = await db_session.scalar(
            select(func.count()).select_from(EpisodeTopic).where(EpisodeTopic.episode_id.in_(episode_ids))
        )
        auto_topic_count_after = auto_topic_count_after or 0
        episode_topic_count_after = episode_topic_count_after or 0

        assert auto_topic_count_after >= 1
        assert episode_topic_count_after > baseline_episode_topic_count
    finally:
        await db_session.execute(delete(EpisodeTopic).where(EpisodeTopic.episode_id.in_(episode_ids)))
        if created_topic_ids:
            await db_session.execute(delete(TopicCluster).where(TopicCluster.id.in_(created_topic_ids)))
        await db_session.execute(delete(Episode).where(Episode.id.in_(episode_ids)))
        await db_session.execute(delete(Podcast).where(Podcast.id == podcast.id))
        if setting_preexisted:
            restored_setting = await db_session.get(Setting, "embedding_model")
            if restored_setting is not None:
                restored_setting.value = previous_setting_value
        else:
            await db_session.execute(delete(Setting).where(Setting.key == "embedding_model"))
        await db_session.commit()


def test_reduce_dimensions_caps_components():
    rng = np.random.default_rng(0)
    assert clustering.reduce_dimensions(rng.normal(size=(10, 64)).astype(np.float32)).shape == (10, 9)
    assert clustering.reduce_dimensions(rng.normal(size=(200, 64)).astype(np.float32)).shape == (200, 50)
    assert clustering.reduce_dimensions(rng.normal(size=(200, 20)).astype(np.float32)).shape == (200, 20)


@pytest.mark.asyncio
async def test_run_clustering_assigns_episodes_by_mean_vector(db_session, monkeypatch):
    async def fake_generate_label(session, representatives):
        assert all(r["text"].startswith("group") for r in representatives)
        return "Test Topic"

    monkeypatch.setattr(clustering, "_generate_label", fake_generate_label)

    model_setting = await db_session.get(Setting, "embedding_model")
    previous = model_setting.value if model_setting else None
    if model_setting is None:
        db_session.add(Setting(key="embedding_model", value=DEFAULT_EMBEDDING_MODEL))
    else:
        model_setting.value = DEFAULT_EMBEDDING_MODEL

    podcast = Podcast(id=uuid.uuid4(), title="Per-episode Podcast")
    db_session.add(podcast)
    await db_session.flush()

    dim = 3072
    rng = np.random.default_rng(2)
    groups: dict[uuid.UUID, int] = {}
    for g, axis in enumerate((0, 1)):
        for e in range(6):
            ep = Episode(
                id=uuid.uuid4(),
                podcast_id=podcast.id,
                guid=f"pe-{uuid.uuid4()}",
                title=f"ep {g}-{e}",
                audio_url="https://example.com/pe.mp3",
                published_at=datetime(2024, 1, 1, tzinfo=UTC),
                status="ready",
            )
            db_session.add(ep)
            await db_session.flush()
            tr = Transcript(id=uuid.uuid4(), episode_id=ep.id, full_text="t", detected_language="en")
            db_session.add(tr)
            await db_session.flush()
            groups[ep.id] = g
            for i in range(4):
                vec = np.zeros(dim, dtype=np.float32)
                vec[axis] = 1.0
                vec += rng.normal(0.0, 0.01, size=dim).astype(np.float32)
                db_session.add(
                    TranscriptChunk(
                        transcript_id=tr.id,
                        chunk_index=i,
                        text=f"group{g} ep{e} chunk{i}",
                        embedding=(vec / np.linalg.norm(vec)).tolist(),
                        embedding_model=DEFAULT_EMBEDDING_MODEL,
                    )
                )
            # A chunk from another model must be ignored.
            db_session.add(
                TranscriptChunk(
                    transcript_id=tr.id,
                    chunk_index=99,
                    text="other model",
                    embedding=None,
                    embedding_model="other/model",
                )
            )
    await db_session.commit()

    try:
        await clustering.run_clustering()
        rows = (
            await db_session.execute(
                select(EpisodeTopic.episode_id, EpisodeTopic.topic_id, EpisodeTopic.score).where(
                    EpisodeTopic.episode_id.in_(list(groups))
                )
            )
        ).all()
        assert len(rows) == len(groups)  # each episode in exactly one topic
        topic_of = {r.episode_id: r.topic_id for r in rows}
        for g in (0, 1):
            assert len({topic_of[e] for e, gg in groups.items() if gg == g}) == 1
        assert (
            topic_of[next(e for e, g in groups.items() if g == 0)]
            != topic_of[next(e for e, g in groups.items() if g == 1)]
        )
        assert all(0.0 <= r.score <= 1.0 for r in rows)
        topics = (
            (await db_session.execute(select(TopicCluster).where(TopicCluster.id.in_(set(topic_of.values())))))
            .scalars()
            .all()
        )
        for t in topics:
            assert len(t.embedding) == dim
            assert 1 <= len(t.representative_chunks) <= clustering.REPRESENTATIVES_PER_CLUSTER
            assert {"chunk_id", "episode_id", "podcast_id", "text", "start_time", "end_time"} <= set(
                t.representative_chunks[0]
            )
    finally:
        await db_session.execute(delete(EpisodeTopic).where(EpisodeTopic.episode_id.in_(list(groups))))
        await db_session.execute(delete(TopicCluster).where(TopicCluster.source == "auto"))
        await db_session.execute(delete(Episode).where(Episode.podcast_id == podcast.id))
        await db_session.execute(delete(Podcast).where(Podcast.id == podcast.id))
        s = await db_session.get(Setting, "embedding_model")
        if previous is None:
            await db_session.delete(s)
        else:
            s.value = previous
        await db_session.commit()


def _unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_assign_topics_hybrid_threshold():
    centroids = np.stack([_unit(1, 0, 0), _unit(0, 1, 0)])
    matrix = np.stack(
        [
            # loose clusters (member score ~0.64) so the threshold stays low
            _unit(1, 0, 1.2),  # 0 member of topic 0
            _unit(1, 0, -1.2),  # 1 member of topic 0
            _unit(0, 1, 1.2),  # 2 member of topic 1
            _unit(0, 1, -1.2),  # 3 member of topic 1
            _unit(1, 1, 0),  # 4 member of topic 0, but between both centroids (0.707 each)
            _unit(0.9, 0.1, 0.1),  # 5 noise, close to topic 0
            _unit(0, 0, 1),  # 6 noise, far away
        ]
    )
    labels = np.array([0, 0, 1, 1, 0, -1, -1])

    result = clustering.assign_topics(matrix, centroids, labels)
    pairs = {(e, k) for e, k, _ in result}

    assert len(pairs) == len(result)  # no duplicates
    assert {(0, 0), (1, 0), (2, 1), (3, 1), (4, 0)} <= pairs  # members keep their topic
    assert (4, 1) in pairs  # between two centroids → both topics
    assert (5, 0) in pairs  # close noise episode joins
    assert not any(e == 6 for e, _ in pairs)  # far noise gets nothing
    assert all(0.0 <= s <= 1.0 for _, _, s in result)


def test_assign_topics_members_kept_even_with_low_score():
    centroids = np.stack([_unit(1, 0)])
    matrix = np.stack([_unit(1, 0), _unit(1, 0), _unit(-1, 0.01)])
    result = clustering.assign_topics(matrix, centroids, np.array([0, 0, 0]))
    assert {(e, k) for e, k, _ in result} == {(0, 0), (1, 0), (2, 0)}
    assert all(0.0 <= s <= 1.0 for _, _, s in result)
