import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import delete, update

from app.adapters.rss import RSSSourceAdapter
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.services import queue_manager
from app.services.queue_manager import EpisodeQueue


@pytest.fixture
async def podcast(db_session):
    p = Podcast(title="Queue test", auto_process=False)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


async def _add_episode(db_session, podcast, guid, **kw) -> Episode:
    ep = Episode(podcast_id=podcast.id, guid=guid, title=guid, audio_url=f"https://example.com/{guid}.mp3", **kw)
    db_session.add(ep)
    await db_session.commit()
    return ep


async def _reload(db_session, ep) -> Episode:
    ep_id = ep.id
    db_session.expire_all()
    return await db_session.get(Episode, ep_id)


def _idle_queue() -> EpisodeQueue:
    q = EpisodeQueue()
    q._worker_count = 0
    return q


@pytest.fixture
def fetch_calls(monkeypatch):
    calls = {"n": 0, "exc": None}

    async def fetch(self, url):
        calls["n"] += 1
        raise calls["exc"]

    monkeypatch.setattr(RSSSourceAdapter, "fetch_audio", fetch)
    return calls


def _http_503(url="https://example.com/a.mp3") -> httpx.HTTPStatusError:
    req = httpx.Request("GET", url)
    return httpx.HTTPStatusError("Server error '503'", request=req, response=httpx.Response(503, request=req))


async def test_start_turns_interruption_into_scheduled_retry(db_session, podcast):
    ep = await _add_episode(db_session, podcast, "int-a", status="transcribing")
    untouched = await _add_episode(db_session, podcast, "plain-new", status="new")
    q = _idle_queue()
    await q.start()
    try:
        queued = set(q.get_queued_ids())
        assert str(ep.id) not in queued
        # `new` episodes of non-auto podcasts were never started; don't spend money on them.
        assert str(untouched.id) not in queued
        ep = await _reload(db_session, ep)
        assert ep.status == "error"
        assert ep.error_message == "timeout: interrupted during transcribing"
        assert ep.retry_count == 1
        delay = ep.next_retry_at - datetime.now(UTC)
        assert timedelta(minutes=9) < delay <= timedelta(minutes=10)

        ep.next_retry_at = datetime.now(UTC) - timedelta(seconds=1)
        await db_session.commit()
        await q.stale_check()
        assert str(ep.id) in q.get_queued_ids()
    finally:
        await q.stop()


async def test_start_interruption_without_budget_is_final(db_session, podcast):
    ep = await _add_episode(db_session, podcast, "int-spent", status="transcribing", retry_count=3)
    q = _idle_queue()
    await q.start()
    try:
        assert str(ep.id) not in q.get_queued_ids()
        ep = await _reload(db_session, ep)
        assert ep.status == "error"
        assert ep.retry_count == 4
        assert ep.next_retry_at is None
        await q.stale_check()
        assert str(ep.id) not in q.get_queued_ids()
    finally:
        await q.stop()


async def test_stale_running_episode_consumes_retry_budget(db_session, podcast):
    ep = await _add_episode(db_session, podcast, "stale", status="indexing")
    await db_session.execute(
        update(Episode).where(Episode.id == ep.id).values(updated_at=datetime.now(UTC) - timedelta(hours=5))
    )
    await db_session.commit()
    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()
    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert ep.error_message == "timeout: interrupted during indexing"
    assert ep.retry_count == 1


async def test_transient_error_retried_after_next_retry_at(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "transient")
    fetch_calls["exc"] = _http_503()
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert ep.error_message.startswith("download: ")
    assert "503" in ep.error_message
    assert ep.retry_count == 1
    delay = ep.next_retry_at - datetime.now(UTC)
    assert timedelta(minutes=9) < delay <= timedelta(minutes=10)

    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()

    ep.next_retry_at = datetime.now(UTC) - timedelta(seconds=1)
    await db_session.commit()
    await q.stale_check()
    assert str(ep.id) in q.get_queued_ids()


async def test_fourth_failure_not_retried(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "fourth", status="error", retry_count=3)
    fetch_calls["exc"] = _http_503()
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert ep.retry_count == 4
    assert ep.next_retry_at is None
    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()


async def test_non_transient_error_not_retried(db_session, podcast, fetch_calls):
    from app.services.pipeline import process_episode

    ep = await _add_episode(db_session, podcast, "permanent")
    fetch_calls["exc"] = ValueError("bad audio")
    await process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "error"
    assert not ep.error_message.startswith(queue_manager.TRANSIENT_PREFIXES)
    assert "bad audio" in ep.error_message
    assert ep.next_retry_at is None
    q = _idle_queue()
    await q.stale_check()
    assert str(ep.id) not in q.get_queued_ids()


async def _drain(q: EpisodeQueue):
    for _ in range(100):
        if q._queue.empty() and not q._currently_processing:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("queue did not drain")


async def test_duplicate_enqueue_after_error_does_not_rerun(db_session, podcast, fetch_calls):
    ep = await _add_episode(db_session, podcast, "dup")
    fetch_calls["exc"] = _http_503()
    q = EpisodeQueue()
    q._worker_count = 1
    # Simulate a sync_due tick re-enqueueing the id while the first run is in flight.
    q._queue.put_nowait((10, 0, str(ep.id)))
    q._queue.put_nowait((10, 1, str(ep.id)))
    q._enqueued_ids.add(str(ep.id))
    q._queued_priority[str(ep.id)] = 10
    q._queued_seq[str(ep.id)] = 0
    await q.start()
    try:
        await _drain(q)
        assert fetch_calls["n"] == 1

        # A manual retry always runs and restarts the retry budget.
        await q.enqueue_episodes([str(ep.id)], force=True)
        await _drain(q)
        assert fetch_calls["n"] == 2
        ep = await _reload(db_session, ep)
        assert ep.retry_count == 1
    finally:
        await q.stop()


async def test_reenqueue_while_processing_does_not_start_second_run(db_session, podcast, monkeypatch):
    ep = await _add_episode(db_session, podcast, "inflight")
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def fake_process(episode_id):
        calls["n"] += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 2
    await q.start()
    try:
        q.enqueue_episode(str(ep.id))
        await asyncio.wait_for(started.wait(), timeout=5)
        # Status is still `new` (the fake never commits `downloading`): every path re-enqueues.
        await q.enqueue_episodes([str(ep.id)])
        await q.enqueue_episodes([str(ep.id)], force=True)
        await q.enqueue_new_auto()
        for _ in range(20):
            await asyncio.sleep(0.05)
        assert calls["n"] == 1
        release.set()
        await _drain(q)
        assert calls["n"] == 1
    finally:
        release.set()
        await q.stop()


async def test_success_after_retry_resets_retry_state(db_session, podcast, monkeypatch, tmp_path):
    from app.services import pipeline

    ep = await _add_episode(
        db_session,
        podcast,
        "recovered",
        status="error",
        error_message="download: 503",
        retry_count=2,
        next_retry_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    audio = tmp_path / "a.audio"
    audio.write_bytes(b"audio")

    async def fetch(self, url):
        return audio

    async def transcribe(session, audio):
        return "", [], "test-model", 0.0

    async def summarize(session, text, language):
        return "summary", 0.0

    async def embed(session, texts, header=""):
        return "test-embed", [], 0.0

    monkeypatch.setattr(RSSSourceAdapter, "fetch_audio", fetch)
    monkeypatch.setattr(pipeline, "transcribe_audio", transcribe)
    monkeypatch.setattr(pipeline, "generate_summary", summarize)
    monkeypatch.setattr(pipeline, "embed_chunks", embed)
    await pipeline.process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "ready"
    assert ep.retry_count == 0
    assert ep.next_retry_at is None


async def test_pipeline_bulk_inserts_more_chunks_than_one_statement_allows(db_session, podcast, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from sqlalchemy import func, select

    from app.models.transcript import Transcript, TranscriptChunk
    from app.services import pipeline

    n_chunks = 4100  # 9 params/chunk would exceed asyncpg's 32,767 limit in one VALUES list
    ep = await _add_episode(db_session, podcast, "many-chunks")
    audio = tmp_path / "a.audio"
    audio.write_bytes(b"audio")

    async def fetch(self, url):
        return audio

    async def transcribe(session, audio):
        return "text", [], "test-model", 0.0

    async def summarize(session, text, language):
        return "summary", 0.0

    def chunk(text, segments):
        return [SimpleNamespace(text=f"c{i}", start_time=float(i), end_time=i + 1.0) for i in range(n_chunks)]

    def unit(i):
        vec = [0.0] * 3072
        vec[i % 3072] = 1.0
        return vec

    # Distinct vectors: thousands of identical ones degrade the HNSW graph for later tests.
    async def embed(session, texts, header=""):
        return "test-embed", [unit(i) for i in range(len(texts))], 0.0

    monkeypatch.setattr(RSSSourceAdapter, "fetch_audio", fetch)
    monkeypatch.setattr(pipeline, "transcribe_audio", transcribe)
    monkeypatch.setattr(pipeline, "generate_summary", summarize)
    monkeypatch.setattr(pipeline, "chunk_transcript", chunk)
    monkeypatch.setattr(pipeline, "embed_chunks", embed)
    await pipeline.process_episode(ep.id)

    ep = await _reload(db_session, ep)
    assert ep.status == "ready", ep.error_message
    count, dims, models = (
        await db_session.execute(
            select(
                func.count(),
                func.min(TranscriptChunk.embedding_dim),
                func.count(func.distinct(TranscriptChunk.embedding_model)),
            )
            .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
            .where(Transcript.episode_id == ep.id)
        )
    ).one()
    assert (count, dims, models) == (n_chunks, 3072, 1)


async def test_manual_enqueue_jumps_bulk():
    q = _idle_queue()
    await q.enqueue_episodes([f"bulk-{i}" for i in range(5)])
    q.enqueue_episode("manual", force=True)
    assert q._queue.get_nowait()[2] == "manual"


async def test_fifo_within_priority():
    q = _idle_queue()
    await q.enqueue_episodes(["a", "b", "c"])
    await q.enqueue_episodes(["x", "y"], force=True)
    order = [q._queue.get_nowait()[2] for _ in range(5)]
    assert order == ["x", "y", "a", "b", "c"]


async def test_queued_ids_follow_processing_order():
    q = _idle_queue()
    await q.enqueue_episodes(["a", "b", "c"])
    await q.enqueue_episodes(["x"], force=True)
    await q.enqueue_episodes(["b"], force=True)
    assert q.get_queued_ids() == ["x", "b", "a", "c"]


async def test_queue_page_lists_in_processing_order(client, db_session, podcast, monkeypatch):
    eps = [await _add_episode(db_session, podcast, f"order-{i}") for i in range(3)]
    q = _idle_queue()
    monkeypatch.setattr("app.routers.api_queue.episode_queue", q)
    await q.enqueue_episodes([str(eps[0].id), str(eps[1].id)])
    await q.enqueue_episodes([str(eps[2].id)], force=True)
    body = (await client.get("/api/queue")).json()
    assert [e["id"] for e in body["queued"]] == [str(eps[2].id), str(eps[0].id), str(eps[1].id)]
    assert [e["manual"] for e in body["queued"]] == [True, False, False]


async def test_upgrade_queued_auto_to_manual_runs_once_early(db_session, podcast, monkeypatch):
    bulk = [await _add_episode(db_session, podcast, f"up-bulk-{i}") for i in range(3)]
    target = await _add_episode(db_session, podcast, "up-target")
    ran: list[str] = []

    async def fake_process(episode_id):
        ran.append(episode_id)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.enqueue_episodes([str(e.id) for e in bulk] + [str(target.id)])
    await q.enqueue_episodes([str(target.id)], force=True)
    assert q.status()["queue_size"] == 4
    await q.start()
    try:
        await _drain(q)
    finally:
        await q.stop()
    assert ran[0] == str(target.id)
    assert ran.count(str(target.id)) == 1
    assert len(ran) == 4


async def test_upgrade_then_auto_reenqueue_after_run_keeps_newer_entry(db_session, podcast, monkeypatch):
    target = await _add_episode(db_session, podcast, "seq-target")
    other = await _add_episode(db_session, podcast, "seq-other")
    tid, oid = str(target.id), str(other.id)
    ran: list[str] = []
    q = EpisodeQueue()
    q._worker_count = 1

    async def fake_process(episode_id):
        ran.append(episode_id)
        if len(ran) == 1 and episode_id == tid:
            # Auto tick re-enqueues the id while the stale auto entry (priority 10) is still queued.
            q._currently_processing.pop(episode_id, None)
            await q.enqueue_episodes([episode_id])

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    await q.enqueue_episodes([tid, oid])  # auto entries, priority 10
    await q.enqueue_episodes([tid], force=True)  # upgrade; the auto entry is now stale
    await q.start()
    try:
        await _drain(q)
    finally:
        await q.stop()
    # One run per live enqueue; the re-enqueued target queues behind `other`, not via the stale entry.
    assert ran == [tid, oid, tid]
    assert q.get_queued_ids() == []


@pytest.fixture
async def auto_podcast(db_session):
    p = Podcast(title="Queue auto test", auto_process=True)
    db_session.add(p)
    await db_session.commit()
    pid = p.id
    yield p
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


async def test_remove_drops_ids_and_worker_skips_stale_entry(db_session, podcast, monkeypatch):
    keep = await _add_episode(db_session, podcast, "rm-keep")
    gone = await _add_episode(db_session, podcast, "rm-gone")
    ran: list[str] = []

    async def fake_process(episode_id):
        ran.append(episode_id)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.enqueue_episodes([str(gone.id), str(keep.id)], force=True)
    assert q.remove([str(gone.id), "not-queued"]) == 1
    assert q.get_queued_ids() == [str(keep.id)]
    assert str(gone.id) not in q._forced_ids
    await q.start()
    try:
        await _drain(q)
    finally:
        await q.stop()
    assert ran == [str(keep.id)]


async def test_remove_skips_running_episode(db_session, podcast, monkeypatch):
    ep = await _add_episode(db_session, podcast, "rm-running")
    q = _idle_queue()
    q._currently_processing[str(ep.id)] = "rm-running"
    removed, skipped = await q.remove_and_hold([str(ep.id)])
    assert (removed, skipped) == (0, [str(ep.id)])
    assert (await _reload(db_session, ep)).queue_hold_at is None


async def test_removed_new_auto_episode_stays_out(db_session, auto_podcast):
    ep = await _add_episode(db_session, auto_podcast, "rm-auto", status="new")
    q = _idle_queue()
    await q.enqueue_new_auto()
    assert str(ep.id) in q.get_queued_ids()
    removed, skipped = await q.remove_and_hold([str(ep.id)])
    assert (removed, skipped) == (1, [])
    assert (await _reload(db_session, ep)).queue_hold_at is not None
    await q.enqueue_new_auto()
    await q.stale_check()
    await q.start()
    try:
        assert str(ep.id) not in q.get_queued_ids()
    finally:
        await q.stop()


async def test_removed_transient_error_not_retried(db_session, podcast):
    ep = await _add_episode(
        db_session,
        podcast,
        "rm-err",
        status="error",
        error_message="download: 503",
        retry_count=1,
        next_retry_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    q = _idle_queue()
    await q.enqueue_retryable_errors()
    assert str(ep.id) in q.get_queued_ids()
    await q.remove_and_hold([str(ep.id)])
    await q.enqueue_retryable_errors()
    assert str(ep.id) not in q.get_queued_ids()


async def test_manual_process_clears_hold_and_runs(db_session, auto_podcast, monkeypatch):
    ep = await _add_episode(db_session, auto_podcast, "rm-manual", queue_hold_at=datetime.now(UTC))
    ran: list[str] = []

    async def fake_process(episode_id):
        ran.append(episode_id)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.start()
    try:
        assert str(ep.id) not in q.get_queued_ids()
        await q.enqueue_episodes([str(ep.id)], force=True)
        await _drain(q)
    finally:
        await q.stop()
    assert ran == [str(ep.id)]
    assert (await _reload(db_session, ep)).queue_hold_at is None


async def test_held_episode_not_run_by_auto_entry(db_session, podcast, monkeypatch):
    ep = await _add_episode(db_session, podcast, "rm-race", queue_hold_at=datetime.now(UTC))
    ran: list[str] = []

    async def fake_process(episode_id):
        ran.append(episode_id)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.enqueue_episodes([str(ep.id)])
    await q.start()
    try:
        await _drain(q)
    finally:
        await q.stop()
    assert ran == []


async def test_clear_holds_everything_dropped(db_session, auto_podcast):
    ids = [(await _add_episode(db_session, auto_podcast, f"clr-{i}")).id for i in range(2)]
    q = _idle_queue()
    await q.enqueue_new_auto()
    await q.clear()
    assert q.get_queued_ids() == []
    db_session.expire_all()
    for eid in ids:
        assert (await db_session.get(Episode, eid)).queue_hold_at is not None
    await q.enqueue_new_auto()
    assert q.get_queued_ids() == []


async def test_remove_endpoint(client, db_session, podcast, monkeypatch):
    eps = [await _add_episode(db_session, podcast, f"ep-rm-{i}") for i in range(2)]
    q = _idle_queue()
    monkeypatch.setattr("app.routers.api_queue.episode_queue", q)
    await q.enqueue_episodes([str(e.id) for e in eps])
    q._currently_processing[str(eps[1].id)] = "x"
    r = await client.post("/api/queue/remove", json={"episode_ids": [str(e.id) for e in eps]})
    assert r.status_code == 200
    assert r.json() == {"removed": 1, "skipped_running": [str(eps[1].id)]}
    assert (await _reload(db_session, eps[0])).queue_hold_at is not None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"episode_ids": "x"},
        {"episode_ids": ["not-a-uuid"]},
        {"episode_ids": ["00000000-0000-0000-0000-000000000001"] * 1001},
    ],
)
async def test_remove_endpoint_validation(client, body):
    assert (await client.post("/api/queue/remove", json=body)).status_code == 422


async def test_episode_json_exposes_queue_hold_at(client, db_session, podcast):
    ep = await _add_episode(db_session, podcast, "hold-json", queue_hold_at=datetime.now(UTC))
    detail = (await client.get(f"/api/episodes/{ep.id}")).json()
    assert detail["queue_hold_at"]
    listed = (await client.get("/api/episodes", params={"podcast_id": str(podcast.id)})).json()
    items = listed if isinstance(listed, list) else listed.get("items", listed.get("episodes"))
    assert any(i["queue_hold_at"] for i in items)


async def test_remove_while_worker_parked_before_db_read_never_runs(db_session, podcast, monkeypatch):
    ep = await _add_episode(db_session, podcast, "rm-parked")
    eid = str(ep.id)
    ran: list[str] = []
    parked, release = asyncio.Event(), asyncio.Event()

    async def fake_process(episode_id):
        ran.append(episode_id)

    real_session = queue_manager.async_session

    class ParkedSession:
        def __init__(self):
            self._cm = real_session()

        async def __aenter__(self):
            s = await self._cm.__aenter__()
            real_get = s.get

            async def get(model, *a, **kw):
                if model is Episode:
                    parked.set()
                    await release.wait()
                return await real_get(model, *a, **kw)

            s.get = get
            return s

        async def __aexit__(self, *exc):
            return await self._cm.__aexit__(*exc)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    monkeypatch.setattr(queue_manager, "async_session", ParkedSession)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.enqueue_episodes([eid])
    await q.start()
    try:
        await asyncio.wait_for(parked.wait(), timeout=5)
        monkeypatch.setattr(queue_manager, "async_session", real_session)
        removed, skipped = await asyncio.wait_for(q.remove_and_hold([eid]), timeout=5)
        assert (removed, skipped) == (1, [])
        release.set()
        await _drain(q)
    finally:
        release.set()
        await q.stop()
    assert ran == []


async def test_pending_hold_blocks_auto_enqueue():
    q = _idle_queue()
    q._pending_hold.add("p")
    await q.enqueue_episodes(["p"])
    assert q.get_queued_ids() == []
    await q.enqueue_episodes(["p"], force=True)
    assert q.get_queued_ids() == ["p"]


async def test_clear_keeps_id_enqueued_during_hold_await(db_session, auto_podcast, monkeypatch):
    first = await _add_episode(db_session, auto_podcast, "clr-race-a")
    q = _idle_queue()
    await q.enqueue_episodes([str(first.id)])
    real_hold = q._hold

    async def hold(ids):
        assert q.get_queued_ids() == []  # memory dropped before the await
        await q.enqueue_episodes(["late"], force=True)
        await real_hold(ids)

    monkeypatch.setattr(q, "_hold", hold)
    await q.clear()
    assert q.get_queued_ids() == ["late"]


async def test_requeued_automatically_false_when_held(db_session, auto_podcast):
    ep = await _add_episode(db_session, auto_podcast, "held-log", queue_hold_at=datetime.now(UTC))
    assert await EpisodeQueue._requeued_automatically(db_session, ep) is False


async def test_forced_cancel_while_claimed_keeps_hold_and_retries(db_session, podcast, monkeypatch):
    ep = await _add_episode(
        db_session, podcast, "rm-forced", status="error", retry_count=2, queue_hold_at=datetime.now(UTC)
    )
    eid, ep_id = str(ep.id), ep.id
    ran: list[str] = []
    parked, release = asyncio.Event(), asyncio.Event()

    async def fake_process(episode_id):
        ran.append(episode_id)

    async def parked_budget(session):
        parked.set()
        await release.wait()
        return False

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    q._worker_count = 1
    await q.start()
    monkeypatch.setattr(queue_manager, "budget_reached", parked_budget)
    try:
        await q.enqueue_episodes([eid], force=True)
        await asyncio.wait_for(parked.wait(), timeout=5)
        assert await q.remove_and_hold([eid]) == (1, [])
        release.set()
        await _drain(q)
    finally:
        release.set()
        await q.stop()
    assert ran == []
    db_session.expire_all()
    ep = await db_session.get(Episode, ep_id)
    assert ep.queue_hold_at is not None
    assert ep.retry_count == 2


async def test_running_episode_with_empty_title_reported_running(db_session, podcast):
    ep = await _add_episode(db_session, podcast, "rm-empty-title")
    q = _idle_queue()
    q._currently_processing[str(ep.id)] = ""  # running, real title is empty; not merely claimed
    assert await q.remove_and_hold([str(ep.id)]) == (0, [str(ep.id)])


async def test_clear_cancels_claimed_ids(db_session, podcast):
    ep = await _add_episode(db_session, podcast, "clr-claimed")
    eid, ep_id = str(ep.id), ep.id
    q = _idle_queue()
    q._currently_processing[eid] = ""
    q._claimed.add(eid)
    assert await q.clear() == 1
    assert eid in q._cancelled
    db_session.expire_all()
    assert (await db_session.get(Episode, ep_id)).queue_hold_at is not None
