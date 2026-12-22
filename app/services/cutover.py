"""Zero-downtime embedding model cutover: the previous (model, dims) and its cleanup.

When a settings save changes the effective embedding (model, dims), the old
pair is stored as `embedding_previous_model` / `embedding_previous_dimensions`.
While chunks of that pair still exist, semantic search and RAG embed the query
twice (current config, and previous config with an EMPTY query prefix since
the old model's prefix isn't stored) and merge the two lists by rank, never
by raw distance: distances from different models aren't comparable.

Only one previous config is tracked: switching again mid-cutover makes the
chunks of the older-still model invisible to search until re-embedded.

A recipe-only re-embed keeps (model, dims), so old and new chunks share a
space and no dual-read is needed.
"""

import asyncio
import logging

from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session, engine
from app.models.setting import Setting
from app.models.transcript import TranscriptChunk
from app.services.embedder import EmbeddingConfig
from app.services.setting_keys import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_PREVIOUS_DIMENSIONS,
    EMBEDDING_PREVIOUS_MODEL,
    LEGACY_EMBEDDING_DIMENSIONS,
)
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)

PREVIOUS_KEYS = (EMBEDDING_PREVIOUS_MODEL, EMBEDDING_PREVIOUS_DIMENSIONS)

# The 0005 index definition (0013 downgrade holds a frozen copy); used by the test safety net.
LEGACY_3072_INDEX_SQL = """
DO $$
BEGIN
    CREATE INDEX IF NOT EXISTS ix_chunks_embedding_3072
    ON transcript_chunks
    USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE embedding_dim = 3072;
EXCEPTION WHEN others THEN
    RAISE WARNING 'Could not create 3072 hnsw index on transcript_chunks.embedding: %', SQLERRM;
END $$
"""

# Used by "Finish cutover"; migration 0013 holds a frozen copy (drift-tested). Keeps the index while any 3072
# rows remain, when the table is empty (fresh install), or when the configured
# dims are effectively 3072 (explicit '3072', or empty dims with the legacy
# default model, which is also what no settings rows means).
DROP_LEGACY_3072_INDEX_SQL = f"""
DO $$
DECLARE
    dims text := (SELECT NULLIF(btrim(value), '') FROM settings WHERE key = 'embedding_dimensions');
    model text := (SELECT NULLIF(btrim(value), '') FROM settings WHERE key = 'embedding_model');
BEGIN
    IF EXISTS (SELECT 1 FROM transcript_chunks WHERE embedding_dim = 3072)
       OR NOT EXISTS (SELECT 1 FROM transcript_chunks)
       OR dims = '3072'
       OR (dims IS NULL AND COALESCE(model, '{DEFAULT_EMBEDDING_MODEL}') = '{DEFAULT_EMBEDDING_MODEL}') THEN
        RAISE NOTICE 'ix_chunks_embedding_3072 still needed (3072 rows, empty table or 3072 config); keeping it';
    ELSE
        DROP INDEX IF EXISTS ix_chunks_embedding_3072;
    END IF;
END $$
"""


async def get_previous(session: AsyncSession) -> tuple[str, int] | None:
    svc = SettingsService(session)
    model = (await svc.get_str(EMBEDDING_PREVIOUS_MODEL)).strip()
    dims = await svc.get_int(EMBEDDING_PREVIOUS_DIMENSIONS, 0)
    return (model, dims) if model and dims else None


async def set_previous(session: AsyncSession, model: str, dims: int) -> None:
    for key, value in zip(PREVIOUS_KEYS, (model, str(dims)), strict=True):
        row = await session.get(Setting, key)
        if row:
            row.value = value
        else:
            session.add(Setting(key=key, value=value))


async def clear_previous() -> None:
    """In its own session so a read-only caller (search) never commits its own transaction."""
    async with async_session() as session:
        await session.execute(delete(Setting).where(Setting.key.in_(PREVIOUS_KEYS)))
        await session.commit()
    logger.info("Cutover: previous embedding config cleared")


def previous_query_config(model: str, dims: int) -> EmbeddingConfig:
    """The previous model's query prefix is unknown, so it is queried with an empty prefix."""
    legacy = model == DEFAULT_EMBEDDING_MODEL and dims == LEGACY_EMBEDDING_DIMENSIONS
    return EmbeddingConfig(model=model, dimensions=dims, query_prefix="", explicit_dimensions=not legacy)


async def _chunks_exist(session: AsyncSession, model: str, dims: int) -> bool:
    remaining = await session.execute(
        select(func.count()).select_from(
            select(TranscriptChunk.id)
            .where(TranscriptChunk.embedding_dim == dims, TranscriptChunk.embedding_model == model)
            .limit(1)
            .subquery()
        )
    )
    return bool(remaining.scalar())


async def previous_chunks_remain(session: AsyncSession) -> bool:
    """True while a previous config is set and some chunks still carry it."""
    previous = await get_previous(session)
    return previous is not None and await _chunks_exist(session, *previous)


async def dual_read_config(session: AsyncSession, current: EmbeddingConfig) -> EmbeddingConfig | None:
    """The previous config to query too, or None. Clears a previous config with no chunks left."""
    previous = await get_previous(session)
    if previous is None:
        return None
    model, dims = previous
    if (model, dims) == (current.model, current.dimensions):
        return None
    if not await _chunks_exist(session, model, dims):
        # Search (a read path) may write here: clearing is an idempotent settings delete
        # in its own session, so concurrent searches can race on it harmlessly.
        await clear_previous()
        return None
    return previous_query_config(model, dims)


async def embed_queries(client, configs: list[EmbeddingConfig], query: str) -> list[list[float]]:
    """Embed the query per config. A failing previous-config embed only drops the dual-read."""
    current = configs[0]
    embeddings = [
        await client.embed(current.model, current.query_prefix + query, dimensions=current.request_dimensions)
    ]
    for c in configs[1:]:
        try:
            embeddings.append(await client.embed(c.model, c.query_prefix + query, dimensions=c.request_dimensions))
        except Exception as e:
            logger.warning("Cutover: previous-model query embed failed, reading current model only: %r", e)
            break
    return embeddings


def merge_by_rank(lists: list[list[dict]], key: str) -> list[dict]:
    """Merge ranked lists on `key`, keeping each item's best rank (ties: earlier list first)."""
    best: dict[str, tuple[int, int, dict]] = {}
    for li, items in enumerate(lists):
        for rank, item in enumerate(items):
            k = item[key]
            if k not in best or (rank, li) < best[k][:2]:
                best[k] = (rank, li, item)
    return [item for _, _, item in sorted(best.values(), key=lambda t: t[:2])]


_vacuum_task: asyncio.Task | None = None
vacuum_status = "idle"  # idle | running | done | error


async def _vacuum() -> None:
    global vacuum_status
    try:
        autocommit = engine.execution_options(isolation_level="AUTOCOMMIT")
        async with autocommit.connect() as conn:
            await conn.execute(text("VACUUM ANALYZE transcript_chunks"))
        vacuum_status = "done"
    except Exception:
        logger.exception("Cutover: VACUUM ANALYZE failed")
        vacuum_status = "error"


async def finish() -> dict:
    """Guarded drop of the legacy 3072 index now; VACUUM ANALYZE (autocommit) in the background."""
    global _vacuum_task, vacuum_status
    async with engine.connect() as conn:
        await conn.execute(text(DROP_LEGACY_3072_INDEX_SQL))
        exists = await conn.execute(text("SELECT to_regclass('ix_chunks_embedding_3072') IS NOT NULL"))
        kept = bool(exists.scalar())
        await conn.commit()
    if not (_vacuum_task and not _vacuum_task.done()):
        vacuum_status = "running"
        _vacuum_task = asyncio.create_task(_vacuum())
    return {"status": "finished", "legacy_3072_index": kept, "vacuum": vacuum_status}
