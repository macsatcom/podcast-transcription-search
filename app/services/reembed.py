"""Re-embed transcript chunks under the current embedding model, dimension and recipe.

Only runs when explicitly triggered (a change to `embedding_model` or
`embedding_dimensions` in the settings API); never at startup. Bumping
EMBEDDING_RECIPE marks every chunk pending, but the paid run still waits for
an explicit trigger.

Walks every chunk whose `embedding_model`, (for the configured model)
`embedding_dim`, or `embedding_recipe` differs from the target, embeds
``context header + chunk text`` (one header per episode) in batches, and
updates `embedding`, `embedding_model`, `embedding_dim`, `embedding_recipe`
in place. `text` stays the raw chunk.

Fetches 100 pending chunks at a time, writes one `cost_events` row (stage
"reembed") per episode in that batch and commits. Before each batch it checks
the monthly budget; at the cap it stops with status "paused". Progress lives
in two Settings rows that the UI can poll:

- `reembed_status`: "idle" | "running" | "paused" | "error"
- `reembed_progress`: f"{done}/{total}" (or "0/0" when idle)

After a large re-embed, run `VACUUM ANALYZE transcript_chunks`: the HNSW
indexes keep tombstones for every replaced vector until vacuumed.

The job is idempotent: chunks already at the target are skipped, so a
restart mid-run resumes naturally.
"""

import asyncio
import logging
from itertools import groupby

from sqlalchemy import func, or_, select

from app.database import async_session
from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk
from app.services import costs
from app.services.embedder import (
    EMBED_BATCH_SIZE,
    EMBEDDING_RECIPE,
    build_context_header,
    get_embedding_config,
)
from app.services.openrouter import OpenRouterClient, get_api_key

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
STATUS_KEY = "reembed_status"
PROGRESS_KEY = "reembed_progress"
TARGET_KEY = "reembed_target_model"

_lock = asyncio.Lock()
_current_task: asyncio.Task | None = None


async def _set_setting(session, key: str, value: str) -> None:
    existing = await session.get(Setting, key)
    if existing:
        existing.value = value
    else:
        session.add(Setting(key=key, value=value))


async def _target_dim(session, target_model: str) -> int | None:
    """The configured dimension when target_model is the configured model, else None (model default)."""
    config = await get_embedding_config(session)
    return config.dimensions if config.model == target_model else None


def _pending(target_model: str, target_dim: int | None):
    """Chunks whose model, (when known) dimension, or recipe differs from the target."""
    conditions = [
        TranscriptChunk.embedding_model != target_model,
        TranscriptChunk.embedding_recipe.is_distinct_from(EMBEDDING_RECIPE),
    ]
    if target_dim is not None:
        conditions.append(TranscriptChunk.embedding_dim != target_dim)
    return or_(*conditions)


async def _count_pending(session, target_model: str, target_dim: int | None) -> int:
    result = await session.execute(select(func.count(TranscriptChunk.id)).where(_pending(target_model, target_dim)))
    return int(result.scalar() or 0)


async def get_status() -> dict:
    """Snapshot of the current re-embed run for the UI."""
    async with async_session() as session:
        rows = await session.execute(select(Setting).where(Setting.key.in_([STATUS_KEY, PROGRESS_KEY, TARGET_KEY])))
        kv = {row.Setting.key: row.Setting.value for row in rows.all()}

    return {
        "status": kv.get(STATUS_KEY, "idle"),
        "progress": kv.get(PROGRESS_KEY, "0/0"),
        "target_model": kv.get(TARGET_KEY, ""),
    }


async def estimate(target_model: str) -> dict:
    """Count chunks/episodes that would be re-embedded under target_model."""
    async with async_session() as session:
        target_dim = await _target_dim(session, target_model)
        chunk_count = await _count_pending(session, target_model, target_dim)
        ep_result = await session.execute(
            select(func.count(func.distinct(TranscriptChunk.transcript_id))).where(_pending(target_model, target_dim))
        )
        episode_count = int(ep_result.scalar() or 0)
    return {
        "chunks": chunk_count,
        "episodes": episode_count,
        "target_model": target_model,
    }


async def _reembed_episode(
    session, client, target_model, dimensions, target_dim, episode, podcast_title, summary, chunks
) -> None:
    """Embed one episode's pending chunks with its context header and log the spend."""
    header = build_context_header(podcast_title, episode.title, summary)
    embeddings: list[list[float]] = []
    cost = 0.0

    def record_cost() -> None:
        if cost:
            session.add(
                CostEvent(
                    episode_id=episode.id,
                    podcast_id=episode.podcast_id,
                    stage="reembed",
                    model=target_model,
                    amount=cost,
                )
            )

    try:
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            vectors, batch_cost = await client.embed_batch_with_cost(
                target_model, [header + c.text for c in chunks[start : start + EMBED_BATCH_SIZE]], dimensions
            )
            embeddings.extend(vectors)
            cost += batch_cost
    except Exception:
        # Earlier slices were paid for: keep them in the ledger.
        record_cost()
        await session.commit()
        raise
    record_cost()
    wrong = {len(v) for v in embeddings} - {target_dim} if target_dim is not None else set()
    if wrong:
        # Would stay pending forever and loop; stop instead (keeping the ledger row).
        await session.commit()
        raise ValueError(f"Got {sorted(wrong)}-dim embeddings, expected {target_dim}")
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        chunk.embedding = embedding
        chunk.embedding_model = target_model
        chunk.embedding_dim = len(embedding)
        chunk.embedding_recipe = EMBEDDING_RECIPE


async def _reembed_loop(target_model: str) -> None:
    """The long-running worker: batched per episode, one commit per fetch batch."""
    logger.info("Re-embed: starting under %s", target_model)
    total_done = 0
    try:
        async with async_session() as session:
            config = await get_embedding_config(session)
            dimensions = config.request_dimensions if config.model == target_model else None
            target_dim = config.dimensions if config.model == target_model else None
            total = await _count_pending(session, target_model, target_dim)
            await _set_setting(session, STATUS_KEY, "running")
            await _set_setting(session, PROGRESS_KEY, f"0/{total}")
            await _set_setting(session, TARGET_KEY, target_model)
            await session.commit()
            api_key = await get_api_key(session)

        if total == 0:
            async with async_session() as session:
                await _set_setting(session, STATUS_KEY, "idle")
                await _set_setting(session, PROGRESS_KEY, "0/0")
                await session.commit()
            logger.info("Re-embed: nothing to do")
            return

        async with OpenRouterClient(api_key=api_key) as client:
            while True:
                async with async_session() as session:
                    if await costs.budget_reached(session):
                        await _set_setting(session, STATUS_KEY, "paused")
                        await session.commit()
                        logger.warning("Re-embed: monthly budget reached, paused at %d/%d chunks", total_done, total)
                        return
                    result = await session.execute(
                        select(TranscriptChunk, Episode, Podcast.title, Transcript.summary)
                        .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
                        .join(Episode, Episode.id == Transcript.episode_id)
                        .join(Podcast, Podcast.id == Episode.podcast_id)
                        .where(_pending(target_model, target_dim))
                        .order_by(TranscriptChunk.transcript_id, TranscriptChunk.chunk_index)
                        .limit(BATCH_SIZE)
                    )
                    rows = result.all()
                    if not rows:
                        break

                    for _, group in groupby(rows, key=lambda r: r[0].transcript_id):
                        group = list(group)
                        _, episode, podcast_title, summary = group[0]
                        await _reembed_episode(
                            session,
                            client,
                            target_model,
                            dimensions,
                            target_dim,
                            episode,
                            podcast_title,
                            summary,
                            [r[0] for r in group],
                        )

                    total_done += len(rows)
                    await _set_setting(session, PROGRESS_KEY, f"{total_done}/{total}")
                    await session.commit()

        async with async_session() as session:
            await _set_setting(session, STATUS_KEY, "idle")
            await _set_setting(session, PROGRESS_KEY, f"{total_done}/{total_done}")
            await session.commit()
        logger.info("Re-embed: done — %d chunks under %s", total_done, target_model)

    except asyncio.CancelledError:
        logger.warning("Re-embed: cancelled at %d chunks", total_done)
        async with async_session() as session:
            await _set_setting(session, STATUS_KEY, "idle")
            await session.commit()
        raise
    except Exception as e:
        logger.exception("Re-embed: aborted: %s", e)
        async with async_session() as session:
            await _set_setting(session, STATUS_KEY, "error")
            await session.commit()


async def trigger_reembed(target_model: str) -> dict:
    """Start a background re-embed task. No-op if one is already running."""
    global _current_task
    async with _lock:
        if _current_task and not _current_task.done():
            return {"started": False, "reason": "already_running"}
        _current_task = asyncio.create_task(_reembed_loop(target_model))
    return {"started": True, "target_model": target_model}


async def cancel_reembed() -> dict:
    """Cancel an in-flight re-embed run."""
    global _current_task
    async with _lock:
        if _current_task and not _current_task.done():
            _current_task.cancel()
            return {"cancelled": True}
    return {"cancelled": False}
