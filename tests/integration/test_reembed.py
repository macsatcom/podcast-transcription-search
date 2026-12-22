import asyncio
import uuid

import pytest
from sqlalchemy import delete, select

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk
from app.services import reembed

OLD_MODEL = "old/model"
TARGET = "target/model"


class FakeClient:
    def __init__(self, block_after: int | None = None, dim: int = 3072):
        self.dim = dim
        self.calls: list[str] = []
        self.block_after = block_after
        self.blocked = asyncio.Event()

    def __call__(self, api_key=None):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def embed(self, model, text, dimensions=None):
        if self.block_after is not None and len(self.calls) >= self.block_after:
            self.blocked.set()
            await asyncio.Event().wait()
        self.calls.append(text)
        return [0.1] * self.dim


@pytest.fixture
async def chunks(db_session, monkeypatch):
    async def fake_key(session=None):
        return "test-key"

    monkeypatch.setattr(reembed, "get_api_key", fake_key)
    monkeypatch.setattr(reembed, "BATCH_SIZE", 1)

    podcast = Podcast(id=uuid.uuid4(), title="Reembed test")
    db_session.add(podcast)
    await db_session.flush()
    episode = Episode(podcast_id=podcast.id, guid=f"g-{uuid.uuid4()}", title="ep", audio_url="https://x/a.mp3")
    db_session.add(episode)
    await db_session.flush()
    transcript = Transcript(episode_id=episode.id, full_text="t")
    db_session.add(transcript)
    await db_session.flush()
    db_session.add_all(
        [
            TranscriptChunk(transcript_id=transcript.id, chunk_index=0, text="done", embedding_model=TARGET),
            TranscriptChunk(transcript_id=transcript.id, chunk_index=1, text="b", embedding_model=OLD_MODEL),
            TranscriptChunk(transcript_id=transcript.id, chunk_index=2, text="c", embedding_model=OLD_MODEL),
        ]
    )
    await db_session.commit()
    pid, tid = podcast.id, transcript.id
    yield tid
    await db_session.rollback()
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.execute(
        delete(Setting).where(Setting.key.in_([reembed.STATUS_KEY, reembed.PROGRESS_KEY, reembed.TARGET_KEY]))
    )
    await db_session.commit()


async def _models(db_session, tid) -> dict[str, str]:
    db_session.expire_all()
    rows = await db_session.execute(select(TranscriptChunk).where(TranscriptChunk.transcript_id == tid))
    return {c.text: c.embedding_model for c in rows.scalars()}


async def test_skips_chunks_already_at_target(db_session, chunks, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", client)

    await reembed._reembed_loop(TARGET)

    assert "done" not in client.calls
    assert {"b", "c"} <= set(client.calls)
    assert await _models(db_session, chunks) == {"done": TARGET, "b": TARGET, "c": TARGET}
    assert (await reembed.get_status())["status"] == "idle"


async def test_resumes_after_cancellation(db_session, chunks, monkeypatch):
    first = FakeClient(block_after=1)
    monkeypatch.setattr(reembed, "OpenRouterClient", first)
    task = asyncio.create_task(reembed._reembed_loop(TARGET))
    await asyncio.wait_for(first.blocked.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (await reembed.get_status())["status"] == "idle"
    models = await _models(db_session, chunks)
    finished = [t for t in ("b", "c") if models[t] == TARGET]
    pending = [t for t in ("b", "c") if models[t] == OLD_MODEL]
    assert len(finished) == 1 and len(pending) == 1

    second = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", second)
    await reembed._reembed_loop(TARGET)

    assert pending[0] in second.calls
    assert finished[0] not in second.calls
    assert "done" not in second.calls
    assert await _models(db_session, chunks) == {"done": TARGET, "b": TARGET, "c": TARGET}


async def test_reembeds_chunks_whose_dimension_differs(db_session, chunks, monkeypatch):
    db_session.add(Setting(key="embedding_model", value=TARGET))
    await db_session.commit()
    try:
        client = FakeClient(dim=2048)
        monkeypatch.setattr(reembed, "OpenRouterClient", client)

        await reembed._reembed_loop(TARGET)

        # "done" has the target model but the old 3072 dimension.
        assert sorted(client.calls) == ["b", "c", "done"]
        db_session.expire_all()
        rows = await db_session.execute(select(TranscriptChunk).where(TranscriptChunk.transcript_id == chunks))
        assert {c.embedding_dim for c in rows.scalars()} == {2048}
    finally:
        await db_session.execute(delete(Setting).where(Setting.key == "embedding_model"))
        await db_session.commit()
