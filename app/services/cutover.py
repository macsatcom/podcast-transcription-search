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

# Shared with migration 0013. Never drops the index while any 3072 rows remain,
# so a final config that is itself 3072-dim keeps its index. An empty table
# (fresh install, whose default config is 3072) keeps it too.
DROP_LEGACY_3072_INDEX_SQL = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM transcript_chunks WHERE embedding_dim = 3072)
       OR NOT EXISTS (SELECT 1 FROM transcript_chunks) THEN
        RAISE NOTICE 'transcript_chunks has 3072-dim rows or no rows; keeping ix_chunks_embedding_3072';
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


async def dual_read_config(session: AsyncSession, current: EmbeddingConfig) -> EmbeddingConfig | None:
    """The previous config to query too, or None. Clears a previous config with no chunks left."""
    previous = await get_previous(session)
    if previous is None:
        return None
    model, dims = previous
    if (model, dims) == (current.model, current.dimensions):
        return None
    remaining = await session.execute(
        select(func.count()).select_from(
            select(TranscriptChunk.id)
            .where(TranscriptChunk.embedding_dim == dims, TranscriptChunk.embedding_model == model)
            .limit(1)
            .subquery()
        )
    )
    if not remaining.scalar():
        await clear_previous()
        return None
    return previous_query_config(model, dims)


def merge_by_rank(lists: list[list[dict]], key: str) -> list[dict]:
    """Merge ranked lists on `key`, keeping each item's best rank (ties: earlier list first)."""
    best: dict[str, tuple[int, int, dict]] = {}
    for li, items in enumerate(lists):
        for rank, item in enumerate(items):
            k = item[key]
            if k not in best or (rank, li) < best[k][:2]:
                best[k] = (rank, li, item)
    return [item for _, _, item in sorted(best.values(), key=lambda t: t[:2])]


async def finish() -> dict:
    """Guarded drop of the legacy 3072 index plus VACUUM ANALYZE (needs autocommit)."""
    autocommit = engine.execution_options(isolation_level="AUTOCOMMIT")
    async with autocommit.connect() as conn:
        await conn.execute(text(DROP_LEGACY_3072_INDEX_SQL))
        await conn.execute(text("VACUUM ANALYZE transcript_chunks"))
        exists = await conn.execute(text("SELECT to_regclass('ix_chunks_embedding_3072') IS NOT NULL"))
        kept = bool(exists.scalar())
    return {"status": "finished", "legacy_3072_index": kept}
