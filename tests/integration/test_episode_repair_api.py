import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import delete, select

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.transcript import Transcript, TranscriptChunk

DANISH = "Det er en god vin, og den er ikke dyr. Vi har den med i dag, og jeg kan godt lide den. " * 30
ENGLISH = "And then he went to the front, and it was the worst thing that you could imagine. " * 30


async def _ready_episode(db_session, podcast, text, language):
    ep = Episode(
        id=uuid.uuid4(),
        podcast_id=podcast.id,
        guid=f"g-{uuid.uuid4()}",
        title="Ep",
        audio_url="https://example.com/a.mp3",
        published_at=datetime(2024, 1, 1, tzinfo=UTC),
        status="ready",
        model_used="self-hosted-whisper",
    )
    db_session.add(ep)
    await db_session.flush()
    t = Transcript(episode_id=ep.id, full_text=text, summary="old summary", detected_language=language)
    db_session.add(t)
    await db_session.flush()
    db_session.add(TranscriptChunk(transcript_id=t.id, chunk_index=0, text="chunk"))
    await db_session.commit()
    return ep


_created: list[uuid.UUID] = []


@pytest.fixture(autouse=True)
async def _cleanup(db_session):
    yield
    # Other tests scan all chunks/episodes: leave nothing behind.
    for pid in _created:
        episodes = select(Episode.id).where(Episode.podcast_id == pid)
        transcripts = select(Transcript.id).where(Transcript.episode_id.in_(episodes))
        await db_session.execute(delete(TranscriptChunk).where(TranscriptChunk.transcript_id.in_(transcripts)))
        await db_session.execute(delete(Transcript).where(Transcript.episode_id.in_(episodes)))
        await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
        await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()
    _created.clear()


async def _podcast(db_session, auto_process=True):
    p = Podcast(id=uuid.uuid4(), title="Vin for begyndere", auto_process=auto_process)
    db_session.add(p)
    await db_session.commit()
    _created.append(p.id)
    return p


async def test_reset_batch_deletes_transcripts_and_holds_episodes(client, db_session):
    podcast = await _podcast(db_session, auto_process=True)
    bad = await _ready_episode(db_session, podcast, ENGLISH, "danish")
    good = await _ready_episode(db_session, podcast, DANISH, "danish")

    r = await client.post("/api/episodes/reset-batch", json={"episode_ids": [str(bad.id)], "hold": True})

    assert r.status_code == 200 and r.json()["reset"] == 1
    await db_session.refresh(bad)
    assert bad.status == "new" and bad.queue_hold_at is not None and bad.model_used is None
    assert await db_session.scalar(select(Transcript).where(Transcript.episode_id == bad.id)) is None
    # Untouched neighbours keep their transcript.
    await db_session.refresh(good)
    assert good.status == "ready"


async def test_reset_batch_ignores_unknown_ids(client, db_session):
    r = await client.post("/api/episodes/reset-batch", json={"episode_ids": [str(uuid.uuid4())], "hold": True})
    assert r.status_code == 200 and r.json()["reset"] == 0


async def test_relabel_languages_fixes_labels_and_resummarizes_only_changed(client, db_session):
    podcast = await _podcast(db_session)
    wrong = await _ready_episode(db_session, podcast, DANISH, "english")
    right = await _ready_episode(db_session, podcast, ENGLISH, "english")

    with patch(
        "app.routers.api_episodes.generate_summary", AsyncMock(return_value=("ny dansk opsummering", 0.0))
    ) as gen:
        r = await client.post("/api/episodes/relabel-languages", json={"episode_ids": [str(wrong.id), str(right.id)]})

    assert r.status_code == 200
    assert r.json()["changed"] == [{"episode_id": str(wrong.id), "from": "english", "to": "danish"}]
    gen.assert_awaited_once()
    assert gen.await_args.args[2] == "danish"
    fresh = select(Transcript).execution_options(populate_existing=True)
    t = await db_session.scalar(fresh.where(Transcript.episode_id == wrong.id))
    assert t.detected_language == "danish" and t.summary == "ny dansk opsummering"
    t = await db_session.scalar(fresh.where(Transcript.episode_id == right.id))
    assert t.summary == "old summary"


async def test_reset_all_failed_resets_every_error_and_holds_it(client, db_session):
    podcast = await _podcast(db_session, auto_process=True)
    failed = []
    for _ in range(25):  # more than the 20 the queue page shows
        ep = await _ready_episode(db_session, podcast, ENGLISH, "english")
        ep.status = "error"
        ep.error_message = "[transcribe] All connection attempts failed"
        failed.append(ep)
    ok = await _ready_episode(db_session, podcast, ENGLISH, "english")
    await db_session.commit()

    r = await client.post("/api/queue/reset-failed")

    assert r.status_code == 200 and r.json()["reset"] >= 25
    for ep in failed:
        await db_session.refresh(ep)
        assert ep.status == "new" and ep.error_message is None and ep.queue_hold_at is not None
    await db_session.refresh(ok)
    assert ok.status == "ready"


async def test_queue_page_offers_reset_for_failed(client):
    r = await client.get("/queue")
    assert "resetFailed(" in r.text and "resetAllFailed()" in r.text
