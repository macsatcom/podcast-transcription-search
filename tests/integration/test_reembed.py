import asyncio
import uuid

import pytest
from sqlalchemy import delete, select

from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk
from app.services import costs, reembed, setting_keys
from app.services.embedder import EMBEDDING_RECIPE

OLD_MODEL = "old/model"
TARGET = "target/model"
COST_PER_CALL = 0.01


class FakeClient:
    def __init__(self, block_after: int | None = None, dim: int = 3072):
        self.dim = dim
        self.calls: list[str] = []
        self.inputs: list[str] = []
        self.block_after = block_after
        self.blocked = asyncio.Event()

    def __call__(self, api_key=None):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def embed_batch_with_cost(self, model, texts, dimensions=None):
        if self.block_after is not None and len(self.calls) >= self.block_after:
            self.blocked.set()
            await asyncio.Event().wait()
        self.inputs.extend(texts)
        # Record the raw chunk text after the context header.
        self.calls.extend(t.rsplit("\n\n", 1)[-1] for t in texts)
        return [[0.1] * self.dim for _ in texts], COST_PER_CALL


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
            TranscriptChunk(
                transcript_id=transcript.id,
                chunk_index=0,
                text="done",
                embedding_model=TARGET,
                embedding_recipe=EMBEDDING_RECIPE,
            ),
            TranscriptChunk(transcript_id=transcript.id, chunk_index=1, text="b", embedding_model=OLD_MODEL),
            TranscriptChunk(transcript_id=transcript.id, chunk_index=2, text="c", embedding_model=OLD_MODEL),
        ]
    )
    await db_session.commit()
    pid, tid = podcast.id, transcript.id
    db_session.info["reembed_ids"] = (pid, episode.id)
    yield tid
    await db_session.rollback()
    await db_session.execute(delete(CostEvent).where(CostEvent.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.execute(
        delete(Setting).where(
            Setting.key.in_(
                [reembed.STATUS_KEY, reembed.PROGRESS_KEY, reembed.TARGET_KEY, setting_keys.MONTHLY_BUDGET_USD]
            )
        )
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


async def test_reembeds_chunks_with_null_or_old_recipe_and_sends_header(db_session, chunks, monkeypatch):
    chunk = (
        await db_session.execute(
            select(TranscriptChunk).where(TranscriptChunk.transcript_id == chunks, TranscriptChunk.text == "done")
        )
    ).scalar_one()
    chunk.embedding_recipe = None
    await db_session.commit()
    client = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", client)

    await reembed._reembed_loop(TARGET)

    assert sorted(client.calls) == ["b", "c", "done"]
    assert all(t.startswith("Podcast: Reembed test\nEpisode: ep\n\n") for t in client.inputs)
    db_session.expire_all()
    rows = await db_session.execute(select(TranscriptChunk).where(TranscriptChunk.transcript_id == chunks))
    assert {(c.text, c.embedding_recipe) for c in rows.scalars()} == {
        ("done", EMBEDDING_RECIPE),
        ("b", EMBEDDING_RECIPE),
        ("c", EMBEDDING_RECIPE),
    }


async def test_reembed_writes_ledger_rows_counted_in_month_spend(db_session, chunks, monkeypatch):
    pid, eid = db_session.info["reembed_ids"]
    before = await costs.month_spend(db_session)
    monkeypatch.setattr(reembed, "BATCH_SIZE", 100)
    client = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", client)

    await reembed._reembed_loop(TARGET)

    rows = (await db_session.execute(select(CostEvent).where(CostEvent.podcast_id == pid))).scalars().all()
    assert [(r.stage, r.episode_id, r.model, r.amount) for r in rows] == [("reembed", eid, TARGET, COST_PER_CALL)]
    assert await costs.month_spend(db_session) == pytest.approx(before + COST_PER_CALL)
    by_model = (await costs.monthly_costs(db_session, 1))[0]["by_model"]
    assert any(m["model"] == TARGET for m in by_model)


async def test_reembed_pauses_when_budget_reached(db_session, chunks, monkeypatch):
    spent = await costs.month_spend(db_session)
    db_session.add(Setting(key=setting_keys.MONTHLY_BUDGET_USD, value=str(spent + COST_PER_CALL / 2)))
    await db_session.commit()
    client = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", client)

    await reembed._reembed_loop(TARGET)

    # First batch spends past the cap; the loop stops before the second.
    assert len(client.calls) == 1
    assert (await reembed.get_status())["status"] == "paused"
    models = await _models(db_session, chunks)
    assert sorted(models.values()) == [OLD_MODEL, TARGET, TARGET]

    await db_session.execute(delete(Setting).where(Setting.key == setting_keys.MONTHLY_BUDGET_USD))
    await db_session.commit()
    resumed = FakeClient()
    monkeypatch.setattr(reembed, "OpenRouterClient", resumed)
    await reembed._reembed_loop(TARGET)
    assert len(resumed.calls) == 1
    assert await _models(db_session, chunks) == {"done": TARGET, "b": TARGET, "c": TARGET}
