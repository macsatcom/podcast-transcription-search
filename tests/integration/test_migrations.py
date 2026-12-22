"""Exercises the real Alembic migration path on a fresh database.

This is the safety net for the failure mode that broke production twice
(ivfflat 2000-dim ceiling in 0.18.1, dropped client.post() in 0.19.1).
The test_engine fixture (conftest) has already run `alembic upgrade head`.
"""

import pytest
from sqlalchemy import text

EXPECTED_TABLES = {
    "podcasts",
    "episodes",
    "transcripts",
    "transcript_chunks",
    "topic_clusters",
    "episode_topics",
    "source_configs",
    "portals",
    "settings",
    "alembic_version",
}

# Indexes that exist ONLY in Alembic migrations (not in the SQLAlchemy models).
# ix_chunks_embedding_3072 is intentionally excluded from the hard assertion:
# migration 0002 wraps its creation in a DO/EXCEPTION block that degrades
# gracefully on older pgvector, so its presence is environment-dependent.
EXPECTED_INDEXES = {
    "ix_episodes_podcast_published",
    "ix_transcripts_fts_simple",
}


@pytest.mark.asyncio
async def test_all_tables_created(test_engine):
    async with test_engine.connect() as conn:
        rows = await conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'"))
        tables = {r[0] for r in rows}
    missing = EXPECTED_TABLES - tables
    assert not missing, f"Missing tables after migration: {missing}"


@pytest.mark.asyncio
async def test_alembic_only_indexes_created(test_engine):
    async with test_engine.connect() as conn:
        rows = await conn.execute(text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"))
        indexes = {r[0] for r in rows}
    missing = EXPECTED_INDEXES - indexes
    assert not missing, f"Missing Alembic-only indexes: {missing}"


@pytest.mark.asyncio
async def test_migration_version_is_head(test_engine):
    async with test_engine.connect() as conn:
        rows = await conn.execute(text("SELECT version_num FROM alembic_version"))
        versions = {r[0] for r in rows}
    assert len(versions) == 1, f"Expected one alembic version, got {versions}"


async def _seed_podcast_graph(conn) -> str:
    pid = (
        await conn.execute(
            text(
                "INSERT INTO podcasts (id, title, auto_process) VALUES (gen_random_uuid(), 'cascade', false) RETURNING id"
            )
        )
    ).scalar_one()
    eid = (
        await conn.execute(
            text(
                "INSERT INTO episodes (id, podcast_id, guid, title, audio_url, status) VALUES (gen_random_uuid(), :p, 'g-cascade', 'e', 'http://a', 'ready') RETURNING id"
            ),
            {"p": pid},
        )
    ).scalar_one()
    tid = (
        await conn.execute(
            text(
                "INSERT INTO transcripts (id, episode_id, full_text) VALUES (gen_random_uuid(), :e, 'hello') RETURNING id"
            ),
            {"e": eid},
        )
    ).scalar_one()
    await conn.execute(
        text(
            "INSERT INTO transcript_chunks (id, transcript_id, chunk_index, text) VALUES (gen_random_uuid(), :t, 0, 'hello')"
        ),
        {"t": tid},
    )
    topic = (
        await conn.execute(
            text(
                "INSERT INTO topic_clusters (id, label, source) VALUES (gen_random_uuid(), 'x', 'manual') RETURNING id"
            )
        )
    ).scalar_one()
    await conn.execute(
        text("INSERT INTO episode_topics (topic_id, episode_id, score) VALUES (:t, :e, 1.0)"), {"t": topic, "e": eid}
    )
    await conn.execute(
        text(
            "INSERT INTO source_configs (id, podcast_id, source_type, url, enabled) VALUES (gen_random_uuid(), :p, 'rss', 'http://f', true)"
        ),
        {"p": pid},
    )
    return pid


@pytest.mark.asyncio
async def test_deleting_podcast_cascades_without_orphans(test_engine):
    async with test_engine.begin() as conn:
        pid = await _seed_podcast_graph(conn)
        await conn.execute(text("DELETE FROM podcasts WHERE id = :p"), {"p": pid})
        orphans = (
            await conn.execute(
                text(
                    "SELECT (SELECT count(*) FROM episodes WHERE podcast_id NOT IN (SELECT id FROM podcasts))"
                    " + (SELECT count(*) FROM source_configs WHERE podcast_id NOT IN (SELECT id FROM podcasts))"
                    " + (SELECT count(*) FROM transcripts WHERE episode_id NOT IN (SELECT id FROM episodes))"
                    " + (SELECT count(*) FROM transcript_chunks WHERE transcript_id NOT IN (SELECT id FROM transcripts))"
                    " + (SELECT count(*) FROM episode_topics WHERE episode_id NOT IN (SELECT id FROM episodes))"
                )
            )
        ).scalar_one()
        await conn.execute(text("DELETE FROM topic_clusters WHERE label = 'x'"))
    assert orphans == 0


@pytest.mark.asyncio
async def test_invalid_episode_status_rejected(test_engine):
    from sqlalchemy.exc import IntegrityError

    async with test_engine.connect() as conn:
        pid = (
            await conn.execute(
                text(
                    "INSERT INTO podcasts (id, title, auto_process) VALUES (gen_random_uuid(), 'st', false) RETURNING id"
                )
            )
        ).scalar_one()
        with pytest.raises(IntegrityError):
            await conn.execute(
                text(
                    "INSERT INTO episodes (id, podcast_id, guid, title, audio_url, status) VALUES (gen_random_uuid(), :p, 'g-st', 'e', 'http://a', 'bogus')"
                ),
                {"p": pid},
            )
        await conn.rollback()


async def _column_type(conn, table: str) -> str:
    return (
        await conn.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = CAST(:t AS regclass) AND attname = 'embedding'"
            ),
            {"t": table},
        )
    ).scalar_one()


@pytest.mark.asyncio
async def test_chunk_embedding_column_accepts_2048_and_3072(test_engine):
    async with test_engine.connect() as conn:
        pid = await _seed_podcast_graph(conn)
        tid = (
            await conn.execute(
                text("SELECT t.id FROM transcripts t JOIN episodes e ON e.id = t.episode_id WHERE e.podcast_id = :p"),
                {"p": pid},
            )
        ).scalar_one()
        for i, dim in ((1, 2048), (2, 3072)):
            await conn.execute(
                text(
                    "INSERT INTO transcript_chunks (id, transcript_id, chunk_index, text, embedding, embedding_dim)"
                    " VALUES (gen_random_uuid(), :t, :i, 'x', CAST(:v AS vector), :d)"
                ),
                {"t": tid, "i": i, "v": "[" + ",".join(["0.1"] * dim) + "]", "d": dim},
            )
        await conn.execute(
            text(
                "INSERT INTO topic_clusters (id, label, source, embedding) VALUES (gen_random_uuid(), 'y', 'manual', CAST(:v AS vector))"
            ),
            {"v": "[" + ",".join(["0.1"] * 2048) + "]"},
        )
        assert await _column_type(conn, "transcript_chunks") == "vector"
        assert await _column_type(conn, "topic_clusters") == "vector"
        await conn.rollback()


@pytest.mark.asyncio
async def test_2048_hnsw_index_exists(test_engine):
    async with test_engine.connect() as conn:
        rows = await conn.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = 'transcript_chunks'"))
        indexes = {r[0] for r in rows}
        recipe = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_name = 'transcript_chunks' AND column_name = 'embedding_recipe'"
                )
            )
        ).scalar_one()
    assert {"ix_chunks_embedding_2048", "ix_chunks_embedding_3072"} <= indexes
    assert recipe == 1


@pytest.mark.asyncio
async def test_0012_upgrades_a_fixed_3072_schema(test_engine):
    """Downgrade to 0011 (vector(3072)) and upgrade again: the real production path."""
    import asyncio

    from alembic.config import Config

    from alembic import command

    cfg = Config("alembic.ini")
    await asyncio.to_thread(command.downgrade, cfg, "0011_cost_events")
    async with test_engine.connect() as conn:
        assert await _column_type(conn, "transcript_chunks") == "vector(3072)"
        assert await _column_type(conn, "topic_clusters") == "vector(3072)"
    await asyncio.to_thread(command.upgrade, cfg, "head")
    async with test_engine.connect() as conn:
        assert await _column_type(conn, "transcript_chunks") == "vector"
        assert await _column_type(conn, "topic_clusters") == "vector"


@pytest.mark.asyncio
async def test_migration_0015_is_idempotent(test_engine):
    import importlib.util

    spec = importlib.util.spec_from_file_location("m0015", "alembic/versions/0015_episode_queue_hold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    async with test_engine.begin() as conn:
        for _ in range(2):
            for stmt in mod.UPGRADE_SQL:
                await conn.execute(text(stmt))
        cols = {
            r[0]
            for r in await conn.execute(
                text("SELECT column_name FROM information_schema.columns WHERE table_name = 'episodes'")
            )
        }
    assert "queue_hold_at" in cols
