"""Zero-downtime embedding model cutover (Task 9)."""

import asyncio
import importlib.util
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from sqlalchemy import delete, select, text

from app.database import async_session
from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk
from app.services import clustering, costs, cutover, rag, reembed, setting_keys, sync
from app.services.embedder import EMBEDDING_RECIPE
from app.services.setting_keys import DEFAULT_EMBEDDING_MODEL

NEW = "qwen/qwen3-embedding-8b"
KEYS = [
    setting_keys.OPENROUTER_API_KEY,
    setting_keys.EMBEDDING_MODEL,
    setting_keys.EMBEDDING_DIMENSIONS,
    setting_keys.EMBEDDING_QUERY_PREFIX,
    setting_keys.EMBEDDING_PREVIOUS_MODEL,
    setting_keys.EMBEDDING_PREVIOUS_DIMENSIONS,
    setting_keys.MONTHLY_BUDGET_USD,
    reembed.STATUS_KEY,
    reembed.PROGRESS_KEY,
    reembed.TARGET_KEY,
    reembed.STARTED_AT_KEY,
    reembed.RUN_STARTED_AT_KEY,
    reembed.CONFIRMED_KEY,
    reembed.MESSAGE_KEY,
]


def _axis(dim: int, axis: int = 0) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    vec[axis] = 1.0
    return vec.tolist()


async def _clear_settings(session) -> None:
    await session.execute(delete(Setting).where(Setting.key.in_(KEYS)))


@pytest.fixture
async def corpus(db_session):
    """Committed: current config NEW/2048, previous DEFAULT/3072; one episode per model."""
    await _clear_settings(db_session)
    db_session.add_all(
        [
            Setting(key=setting_keys.OPENROUTER_API_KEY, value="k"),
            Setting(key=setting_keys.EMBEDDING_MODEL, value=NEW),
            Setting(key=setting_keys.EMBEDDING_DIMENSIONS, value="2048"),
            Setting(key=setting_keys.EMBEDDING_QUERY_PREFIX, value="Q: "),
            Setting(key=setting_keys.EMBEDDING_PREVIOUS_MODEL, value=DEFAULT_EMBEDDING_MODEL),
            Setting(key=setting_keys.EMBEDDING_PREVIOUS_DIMENSIONS, value="3072"),
        ]
    )
    pid = uuid.uuid4()
    podcast = Podcast(id=pid, title="Cutover Podcast")
    db_session.add(podcast)
    await db_session.flush()
    episodes = {}
    for name, model, dim, published in (
        ("old", DEFAULT_EMBEDDING_MODEL, 3072, datetime(2098, 1, 1, tzinfo=UTC)),
        ("new", NEW, 2048, datetime(2099, 1, 1, tzinfo=UTC)),
    ):
        episode = Episode(
            podcast_id=podcast.id,
            guid=f"cut-{uuid.uuid4()}",
            title=f"Cutover {name}",
            audio_url="https://example.com/a.mp3",
            published_at=published,
            status="ready",
            media_type="podcast",
        )
        db_session.add(episode)
        await db_session.flush()
        transcript = Transcript(episode_id=episode.id, full_text="kaffe")
        db_session.add(transcript)
        await db_session.flush()
        for i in range(4):
            db_session.add(
                TranscriptChunk(
                    transcript_id=transcript.id,
                    chunk_index=i,
                    text=f"{name} kaffe {i}",
                    embedding=_axis(dim, i % 2),
                    embedding_model=model,
                    embedding_dim=dim,
                    embedding_recipe=EMBEDDING_RECIPE,
                )
            )
        episodes[name] = str(episode.id)
    await db_session.commit()
    yield {"podcast": pid, **episodes}
    await db_session.rollback()
    await db_session.execute(delete(CostEvent).where(CostEvent.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await _clear_settings(db_session)
    await db_session.commit()


def _mock_client(cls):
    instance = cls.return_value
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=None)
    instance.embed = AsyncMock(side_effect=lambda model, text, dimensions=None: _axis(dimensions or 3072))
    return instance


async def _previous(db_session):
    db_session.expire_all()
    return await cutover.get_previous(db_session)


async def test_dual_read_finds_old_and_new_model_episodes(client, db_session, corpus):
    with patch("app.services.searcher.OpenRouterClient") as cls:
        instance = _mock_client(cls)
        resp = await client.get("/api/search?q=kaffe&mode=semantic")

    ids = {r["episode_id"] for r in resp.json()["results"]}
    assert {corpus["old"], corpus["new"]} <= ids
    assert instance.embed.await_count == 2
    (cur_model, cur_text), (prev_model, prev_text) = [c.args for c in instance.embed.await_args_list]
    assert (cur_model, cur_text) == (NEW, "Q: kaffe")
    # The previous model's prefix isn't stored: queried with none.
    assert (prev_model, prev_text) == (DEFAULT_EMBEDDING_MODEL, "kaffe")
    assert await _previous(db_session) == (DEFAULT_EMBEDDING_MODEL, 3072)


async def test_rag_dual_read_retrieves_both_models(db_session, corpus):
    with patch("app.services.rag.OpenRouterClient") as cls:
        instance = _mock_client(cls)
        instance._post = AsyncMock(return_value={"choices": [{"message": {"content": "svar"}}]})
        result = await rag.ask_question(db_session, "kaffe", podcast_ids=[str(corpus["podcast"])])

    assert instance.embed.await_count == 2
    assert {s["episode_id"] for s in result["sources"]} == {corpus["old"], corpus["new"]}


async def test_single_read_and_previous_cleared_after_migration(client, db_session, corpus):
    # A previous config with no chunks left: the cutover is over.
    row = await db_session.get(Setting, setting_keys.EMBEDDING_PREVIOUS_MODEL)
    row.value = "gone/model"
    await db_session.commit()

    with patch("app.services.searcher.OpenRouterClient") as cls:
        instance = _mock_client(cls)
        resp = await client.get("/api/search?q=kaffe&mode=semantic")
        assert instance.embed.await_count == 1
        assert await _previous(db_session) is None
        await client.get("/api/search?q=kaffe&mode=semantic")

    assert instance.embed.await_count == 2
    ids = {r["episode_id"] for r in resp.json()["results"]}
    assert corpus["new"] in ids and corpus["old"] not in ids


@pytest.fixture
async def clean_settings(db_session, monkeypatch):
    calls: list[str] = []

    async def fake_trigger(target_model):
        calls.append(target_model)
        return {"started": True, "target_model": target_model}

    monkeypatch.setattr(reembed, "trigger_reembed", fake_trigger)
    await _clear_settings(db_session)
    await db_session.commit()
    yield calls
    await db_session.rollback()
    await _clear_settings(db_session)
    await db_session.commit()


async def test_save_with_effectively_unchanged_config_does_nothing(client, db_session, clean_settings):
    # Empty dims for the default model already means 3072.
    resp = await client.put(
        "/api/settings", json={"embedding_model": DEFAULT_EMBEDDING_MODEL, "embedding_dimensions": "3072"}
    )
    assert "reembed" not in resp.json()
    assert clean_settings == []
    assert await _previous(db_session) is None


async def test_save_with_new_model_stores_previous_and_triggers(client, db_session, clean_settings):
    resp = await client.put("/api/settings", json={"embedding_model": NEW})
    assert resp.json()["reembed"]["started"] is True
    assert clean_settings == [NEW]
    assert await _previous(db_session) == (DEFAULT_EMBEDDING_MODEL, 3072)


async def test_recipe_only_reembed_does_not_set_previous(client, db_session, clean_settings):
    resp = await client.post("/api/settings/reembed/start")
    assert resp.json()["started"] is True
    assert clean_settings == [DEFAULT_EMBEDDING_MODEL]
    assert await _previous(db_session) is None


async def test_start_is_idempotent(client, db_session, monkeypatch):
    release = asyncio.Event()

    async def fake_loop(target_model):
        await release.wait()

    monkeypatch.setattr(reembed, "_reembed_loop", fake_loop)
    try:
        first = (await client.post("/api/settings/reembed/start")).json()
        second = (await client.post("/api/settings/reembed/start")).json()
    finally:
        release.set()
        await reembed._current_task
    assert first["started"] is True
    assert second == {"started": False, "reason": "already_running"}


def _pricing(price):
    cls = MagicMock()
    instance = cls.return_value
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=None)
    if isinstance(price, Exception):
        instance.prompt_price = AsyncMock(side_effect=price)
    else:
        instance.prompt_price = AsyncMock(return_value=price)
    return cls


async def test_estimate_math_and_remaining_budget(db_session, corpus, monkeypatch):
    db_session.add(Setting(key=setting_keys.MONTHLY_BUDGET_USD, value="1000"))
    await db_session.commit()
    monkeypatch.setattr(reembed, "OpenRouterClient", _pricing(1e-6))

    est = await reembed.estimate(NEW, 2048)

    rows = (
        await db_session.execute(
            select(TranscriptChunk.text)
            .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
            .where(Transcript.episode_id == uuid.UUID(corpus["old"]))
        )
    ).scalars()
    header = reembed.build_context_header("Cutover Podcast", "Cutover old", None)
    own_chars = sum(len(t) + len(header) for t in rows)
    assert est["chunks"] >= 4 and est["episodes"] >= 1
    assert est["estimated_tokens"] >= own_chars // 4
    assert est["estimated_cost"] == pytest.approx(est["estimated_tokens"] * 1e-6, abs=1e-6)
    spend = await costs.month_spend(db_session)
    assert est["budget_remaining"] == pytest.approx(max(1000 - spend, 0), abs=1e-5)
    assert est["exceeds_budget"] is False


async def test_estimate_pricing_unavailable_is_null(db_session, corpus, monkeypatch):
    monkeypatch.setattr(reembed, "OpenRouterClient", _pricing(RuntimeError("down")))
    est = await reembed.estimate(NEW, 2048)
    assert est["chunks"] >= 4
    assert est["estimated_cost"] is None
    monkeypatch.setattr(reembed, "OpenRouterClient", _pricing(None))
    assert (await reembed.estimate(NEW, 2048))["estimated_cost"] is None


async def test_estimate_endpoint_for_unsaved_config(client, corpus, monkeypatch):
    monkeypatch.setattr(reembed, "OpenRouterClient", _pricing(None))
    resp = await client.get("/api/settings/reembed/estimate", params={"target_model": "x/y", "dimensions": "2048"})
    assert resp.status_code == 200
    assert resp.json()["target_dimensions"] == 2048 and resp.json()["chunks"] >= 8


async def _set_status(value: str) -> None:
    async with async_session() as session:
        await reembed._set_setting(session, reembed.STATUS_KEY, value)
        await session.commit()


async def test_paused_run_resumes_from_tick_when_budget_allows(db_session, clean_settings, monkeypatch):
    await _set_status("paused")
    async with async_session() as session:
        await reembed.confirm_target(session)
        await session.commit()
    db_session.add(Setting(key=setting_keys.MONTHLY_BUDGET_USD, value="0.000001"))
    db_session.add(CostEvent(stage="embed", model="m", amount=1.0))
    await db_session.commit()
    try:
        await reembed.resume_if_paused()
        assert clean_settings == []  # still capped

        await db_session.execute(delete(Setting).where(Setting.key == setting_keys.MONTHLY_BUDGET_USD))
        await db_session.commit()
        monkeypatch.setattr(sync.episode_queue, "enqueue_new_auto", AsyncMock())
        await sync.sync_due_sources()
        assert clean_settings == [DEFAULT_EMBEDDING_MODEL]

        clean_settings.clear()
        await _set_status("idle")
        await reembed.resume_if_paused()
        assert clean_settings == []
    finally:
        await db_session.execute(delete(CostEvent).where(CostEvent.model == "m", CostEvent.amount == 1.0))
        await db_session.commit()


async def test_reembed_newest_first_and_clears_previous_when_done(db_session, corpus, monkeypatch):
    order: list[str] = []

    class Client:
        def __init__(self, api_key=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def embed_batch_with_cost(self, model, texts, dimensions=None):
            order.extend(t.rsplit("\n\n", 1)[-1] for t in texts)
            return [_axis(2048) for _ in texts], 0.0

    monkeypatch.setattr(reembed, "OpenRouterClient", Client)
    monkeypatch.setattr(reembed, "get_api_key", AsyncMock(return_value="k"))
    # Make the new-model episode pending too (older recipe) so order is observable.
    await db_session.execute(
        text(
            "UPDATE transcript_chunks SET embedding_recipe = NULL WHERE transcript_id IN "
            "(SELECT id FROM transcripts WHERE episode_id = :e)"
        ),
        {"e": corpus["new"]},
    )
    await db_session.commit()

    await reembed._reembed_loop(NEW)

    # Published 2099 then 2098: ahead of any other test data.
    assert [t.split()[0] for t in order[:8]] == ["new"] * 4 + ["old"] * 4
    assert await _previous(db_session) is None
    status = await reembed.get_status()
    assert status["status"] == "idle" and status["cost_so_far"] == 0.0


async def test_reembed_error_is_shown_in_status_message(db_session, corpus, monkeypatch):
    class Client:
        def __init__(self, api_key=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def embed_batch_with_cost(self, model, texts, dimensions=None):
            raise RuntimeError("provider exploded")

    monkeypatch.setattr(reembed, "OpenRouterClient", Client)
    monkeypatch.setattr(reembed, "get_api_key", AsyncMock(return_value="k"))
    await db_session.execute(text("UPDATE transcript_chunks SET embedding_recipe = NULL"))
    await db_session.commit()

    await reembed._reembed_loop(NEW)

    status = await reembed.get_status()
    assert status["status"] == "error"
    assert "provider exploded" in status["message"]


async def test_finish_refuses_while_pending_or_previous_set(client, db_session, corpus):
    resp = await client.post("/api/settings/reembed/finish")
    assert resp.status_code == 409 and "not finished" in resp.json()["detail"]

    await db_session.execute(
        text("DELETE FROM transcript_chunks WHERE transcript_id IN (SELECT id FROM transcripts WHERE episode_id = :e)"),
        {"e": corpus["old"]},
    )
    await db_session.commit()
    assert await reembed.count_pending_current(db_session) == 0
    resp = await client.post("/api/settings/reembed/finish")
    assert resp.status_code == 409 and "still active" in resp.json()["detail"]


async def test_clustering_skipped_during_cutover(client, corpus, monkeypatch):
    resp = await client.post("/api/insights/clusters/refresh")
    assert resp.json() == {"status": "skipped", "message": "Topics are available after re-embedding finishes."}
    get_config = AsyncMock()
    monkeypatch.setattr(clustering, "get_embedding_config", get_config)
    await clustering.run_clustering()
    get_config.assert_not_called()


async def _index_exists(conn) -> bool:
    return bool((await conn.execute(text("SELECT to_regclass('ix_chunks_embedding_3072') IS NOT NULL"))).scalar())


async def test_0013_guard_keeps_index_with_3072_rows_and_drops_it_without(db_session, corpus):
    conn = await db_session.connection()
    try:
        assert await _index_exists(conn)
        await conn.execute(text(cutover.DROP_LEGACY_3072_INDEX_SQL))
        assert await _index_exists(conn)  # the corpus has 3072 rows

        await conn.execute(text("DELETE FROM transcript_chunks WHERE embedding_dim = 3072"))
        await conn.execute(text(cutover.DROP_LEGACY_3072_INDEX_SQL))
        assert not await _index_exists(conn)
    finally:
        await db_session.rollback()
    assert await _index_exists(await db_session.connection())


async def test_finish_runs_vacuum_and_keeps_index_while_3072_rows_exist(corpus):
    assert await cutover.finish() == {"status": "finished", "legacy_3072_index": True, "vacuum": "running"}
    await cutover._vacuum_task
    assert cutover.vacuum_status == "done"


async def test_interrupted_run_reported_and_resumed_by_start(client, db_session, clean_settings):
    await _set_status("running")  # left over from a process that died
    assert (await reembed.get_status())["status"] == "interrupted"
    await reembed.resume_if_paused()
    assert clean_settings == []  # never auto-started
    resp = await client.post("/api/settings/reembed/start")
    assert resp.json()["started"] is True and clean_settings == [DEFAULT_EMBEDDING_MODEL]


def test_mmr_dual_read_interleaves_models_despite_cosine_scales():
    rng = np.random.default_rng(0)

    def cands(space, n, base):
        q = rng.normal(size=8).astype(np.float32)
        items = []
        for i in range(n):
            # Cosine to own query: ~base, decreasing with rank (one model scores much higher).
            emb = q * (base - 0.01 * i) + rng.normal(size=8).astype(np.float32) * 0.3
            items.append(
                {
                    "embedding": emb,
                    "episode_id": f"{space}{i}",
                    "space": space,
                    "query_vec": q,
                    "chunk_key": f"{space}{i}",
                }
            )
        return items

    a, b = cands("a", 6, 5.0), cands("b", 6, 0.2)
    merged = cutover.merge_by_rank([a, b], "chunk_key")
    rag.normalize_relevance_per_space(merged)
    picked = rag._mmr_select(np.zeros(8, dtype=np.float32), merged, k=4, lambda_=0.7, per_episode_cap=2)
    assert {c["space"] for c in picked} == {"a", "b"}


async def test_effective_change_refused_during_cutover(client, db_session, clean_settings):
    # Stored "running" with no task is reported as "interrupted".
    for status in ("running", "paused", "error"):
        await _set_status(status)
        resp = await client.put("/api/settings", json={"embedding_model": NEW})
        assert resp.status_code == 409, status
        assert resp.json()["detail"] == "Finish or cancel the current cutover first"
    assert (await client.post("/api/settings/reembed/cancel")).json()["cancelled"] is True
    assert (await reembed.get_status())["status"] == "idle"
    assert (await client.put("/api/settings", json={"embedding_model": NEW})).status_code == 200


@pytest.mark.parametrize(
    "rows",
    [{}, {"embedding_dimensions": "3072"}, {"embedding_model": DEFAULT_EMBEDDING_MODEL}],
    ids=["no-settings", "explicit-3072", "legacy-default"],
)
async def test_guard_keeps_index_when_configured_dims_are_3072(db_session, corpus, rows):
    await db_session.execute(delete(Setting).where(Setting.key.in_(["embedding_model", "embedding_dimensions"])))
    for k, v in rows.items():
        db_session.add(Setting(key=k, value=v))
    await db_session.flush()
    conn = await db_session.connection()
    try:
        await conn.execute(text("DELETE FROM transcript_chunks WHERE embedding_dim = 3072"))
        await conn.execute(text(cutover.DROP_LEGACY_3072_INDEX_SQL))
        assert await _index_exists(conn)
    finally:
        await db_session.rollback()


async def test_prompt_price_rejects_negative_or_garbage(monkeypatch):
    from app.services.openrouter import OpenRouterClient

    client = OpenRouterClient(api_key="k")
    for price in ("-1", "abc"):
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"data": [{"id": "m", "pricing": {"prompt": price}}]}
        monkeypatch.setattr(client._http, "get", AsyncMock(return_value=resp))
        assert await client.prompt_price("m") is None
    await client.close()


async def test_resume_requires_reconfirmation_when_target_changed(db_session, clean_settings):
    await _set_status("paused")
    async with async_session() as session:
        await reembed.confirm_target(session)
        await session.commit()
    db_session.add(Setting(key=setting_keys.EMBEDDING_DIMENSIONS, value="2048"))
    await db_session.commit()
    await reembed.resume_if_paused()
    assert clean_settings == []
    status = await reembed.get_status()
    assert status["status"] == "paused" and "confirm" in status["message"]


async def test_previous_embed_failure_falls_back_to_current_read(client, db_session, corpus):
    def embed(model, text, dimensions=None):
        if model == DEFAULT_EMBEDDING_MODEL:
            raise RuntimeError("old model gone")
        return _axis(dimensions)

    with patch("app.services.searcher.OpenRouterClient") as cls:
        _mock_client(cls).embed = AsyncMock(side_effect=embed)
        resp = await client.get("/api/search?q=kaffe&mode=semantic")
    ids = {r["episode_id"] for r in resp.json()["results"]}
    assert corpus["new"] in ids and corpus["old"] not in ids

    with patch("app.services.rag.OpenRouterClient") as cls:
        instance = _mock_client(cls)
        instance.embed = AsyncMock(side_effect=embed)
        result = await rag.ask_question(db_session, "kaffe", podcast_ids=[str(corpus["podcast"])])
    assert {s["episode_id"] for s in result["sources"]} == {corpus["new"]}


async def test_finish_vacuums_in_background(client, db_session, corpus, monkeypatch):
    # Never drop the real index here; the drop path is covered by rolled-back-transaction tests.
    monkeypatch.setattr(cutover, "DROP_LEGACY_3072_INDEX_SQL", "SELECT 1")
    await db_session.execute(
        text("DELETE FROM transcript_chunks WHERE transcript_id IN (SELECT id FROM transcripts WHERE episode_id = :e)"),
        {"e": corpus["old"]},
    )
    await db_session.execute(delete(Setting).where(Setting.key.in_(cutover.PREVIOUS_KEYS)))
    await db_session.commit()
    resp = await client.post("/api/settings/reembed/finish")
    assert resp.status_code == 202 and resp.json() == {
        "status": "finished",
        "legacy_3072_index": True,
        "vacuum": "running",
    }
    await cutover._vacuum_task
    assert (await reembed.get_status())["vacuum"] == "done"


async def test_dual_read_respects_portal_scope_and_ready_only(db_session, corpus):
    from app.services.searcher import search_semantic

    await db_session.execute(text("UPDATE episodes SET status = 'new' WHERE id = :e"), {"e": corpus["old"]})
    await db_session.commit()
    with patch("app.services.searcher.OpenRouterClient") as cls:
        instance = _mock_client(cls)
        scoped = await search_semantic(db_session, "kaffe", podcast_ids=[str(corpus["podcast"])], ready_only=True)
        other = await search_semantic(db_session, "kaffe", podcast_ids=[str(uuid.uuid4())], ready_only=True)
    assert instance.embed.await_count == 4
    assert [r["episode_id"] for r in scoped["results"]] == [corpus["new"]]
    assert other["results"] == []


async def test_second_switch_refused_while_previous_chunks_remain(client, db_session, corpus, monkeypatch):
    # After a cancelled cutover the previous config is still set and its chunks remain.
    trigger = AsyncMock(return_value={"started": True})
    monkeypatch.setattr(reembed, "trigger_reembed", trigger)
    assert (await reembed.get_status())["status"] == "idle"
    resp = await client.put("/api/settings", json={"embedding_model": "openai/text-embedding-3-large"})
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Resume or finish the current cutover first"
    trigger.assert_not_called()
    assert await _previous(db_session) == (DEFAULT_EMBEDDING_MODEL, 3072)


def test_migration_0013_sql_matches_cutover_constants():
    """0013 carries a frozen copy of the guard and index SQL; catch drift from the runtime copy."""
    spec = importlib.util.spec_from_file_location("m0013", "alembic/versions/0013_drop_legacy_3072_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "from app" not in open(spec.origin).read()
    assert mod.DROP_LEGACY_3072_INDEX_SQL == cutover.DROP_LEGACY_3072_INDEX_SQL
    assert mod.LEGACY_3072_INDEX_SQL == cutover.LEGACY_3072_INDEX_SQL
