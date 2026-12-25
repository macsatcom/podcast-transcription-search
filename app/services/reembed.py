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
- `reembed_started_at`: when the cutover began (kept across budget pauses), for cost so far
- `reembed_run_started_at`: when the current run began, for the ETA

Most recently published episodes go first. A run paused by the budget resumes
from the sync_due tick once the cap lifts or the month rolls over (the admin
already confirmed it); startup never starts one. When nothing is pending for
the current config, the cutover's previous config is cleared.

After a large re-embed, run `VACUUM ANALYZE transcript_chunks`: the HNSW
indexes keep tombstones for every replaced vector until vacuumed.

The job is idempotent: chunks already at the target are skipped, so a
restart mid-run resumes naturally.
"""

import asyncio
import logging
from datetime import UTC, datetime
from itertools import groupby

from sqlalchemy import func, or_, select

from app.database import async_session
from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.models.transcript import Transcript, TranscriptChunk
from app.services import costs, cutover
from app.services.embedder import (
    EMBED_BATCH_SIZE,
    EMBEDDING_RECIPE,
    build_context_header,
    default_dimensions,
    get_embedding_config,
)
from app.services.openrouter import OpenRouterClient, get_api_key

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
STATUS_KEY = "reembed_status"
PROGRESS_KEY = "reembed_progress"
TARGET_KEY = "reembed_target_model"
STARTED_AT_KEY = "reembed_started_at"
RUN_STARTED_AT_KEY = "reembed_run_started_at"
# The (model, dims, recipe) the admin confirmed; a paused run only auto-resumes toward it.
CONFIRMED_KEY = "reembed_confirmed_target"
MESSAGE_KEY = "reembed_message"
# Rough tokens per character for the estimate.
CHARS_PER_TOKEN = 4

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


def _pending_select(*columns, target_model: str, target_dim: int | None):
    """The worker's fetch joins, so counts and estimates match what it will actually process."""
    return (
        select(*columns)
        .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
        .join(Episode, Episode.id == Transcript.episode_id)
        .join(Podcast, Podcast.id == Episode.podcast_id)
        .where(_pending(target_model, target_dim))
    )


async def _count_pending(session, target_model: str, target_dim: int | None) -> int:
    result = await session.execute(
        _pending_select(func.count(TranscriptChunk.id), target_model=target_model, target_dim=target_dim)
    )
    return int(result.scalar() or 0)


async def count_pending_current(session) -> int:
    config = await get_embedding_config(session)
    return await _count_pending(session, config.model, config.dimensions)


def _parse_time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


async def get_status() -> dict:
    """Snapshot of the current re-embed run and cutover for the UI."""
    keys = [STATUS_KEY, PROGRESS_KEY, TARGET_KEY, STARTED_AT_KEY, RUN_STARTED_AT_KEY, MESSAGE_KEY]
    async with async_session() as session:
        rows = await session.execute(select(Setting).where(Setting.key.in_(keys)))
        kv = {row.Setting.key: row.Setting.value for row in rows.all()}
        previous = await cutover.get_previous(session)
        started_at = _parse_time(kv.get(STARTED_AT_KEY))
        cost_so_far = None
        if started_at:
            spent = await session.execute(
                select(func.coalesce(func.sum(CostEvent.amount), 0.0)).where(
                    CostEvent.stage == "reembed", CostEvent.created_at >= started_at
                )
            )
            cost_so_far = round(float(spent.scalar_one()), 6)

    status = kv.get(STATUS_KEY, "idle")
    if status == "running" and not is_running():
        # The process restarted mid-run: resumable via the start button, never automatically.
        status = "interrupted"
    progress = kv.get(PROGRESS_KEY, "0/0")
    eta_seconds = None
    run_started = _parse_time(kv.get(RUN_STARTED_AT_KEY))
    done, _, total = progress.partition("/")
    if status == "running" and run_started and done.isdigit() and total.isdigit() and 0 < int(done) < int(total):
        elapsed = (datetime.now(UTC) - run_started).total_seconds()
        eta_seconds = round(elapsed / int(done) * (int(total) - int(done)))

    return {
        "status": status,
        "progress": progress,
        "target_model": kv.get(TARGET_KEY, ""),
        "eta_seconds": eta_seconds,
        "cost_so_far": cost_so_far,
        "previous_model": previous[0] if previous else None,
        "previous_dimensions": previous[1] if previous else None,
        "message": kv.get(MESSAGE_KEY, ""),
        "vacuum": cutover.vacuum_status,
    }


async def estimate(target_model: str, dimensions: int | None = None) -> dict:
    """Pending chunks/episodes, tokens and cost of re-embedding under (target_model, dims).

    `dimensions` None means: the configured dims when target_model is the configured
    model, else that model's default. Cost is None when pricing is unavailable.
    """
    async with async_session() as session:
        if dimensions is None:
            config = await get_embedding_config(session)
            dimensions = config.dimensions if config.model == target_model else default_dimensions(target_model)
        chunk_count = await _count_pending(session, target_model, dimensions)
        per_episode = await session.execute(
            _pending_select(
                Podcast.title,
                Episode.title,
                Transcript.summary,
                func.count(TranscriptChunk.id),
                func.coalesce(func.sum(func.length(TranscriptChunk.text)), 0),
                target_model=target_model,
                target_dim=dimensions,
            ).group_by(Episode.id, Podcast.title, Episode.title, Transcript.summary)
        )
        chars = 0
        episode_count = 0
        for podcast_title, episode_title, summary, n, text_chars in per_episode.all():
            episode_count += 1
            chars += int(text_chars) + n * len(build_context_header(podcast_title, episode_title, summary))
        api_key = await get_api_key(session)
        cap = await costs.get_budget(session)
        remaining = round(max(cap - await costs.month_spend(session), 0.0), 6) if cap is not None else None

    tokens = chars // CHARS_PER_TOKEN
    price = None
    if chunk_count:
        try:
            async with OpenRouterClient(api_key=api_key) as client:
                price = await client.prompt_price(target_model)
        except Exception as e:
            logger.warning("Re-embed estimate: pricing unavailable for %s: %r", target_model, e)
    cost = round(tokens * price, 6) if price is not None else (0.0 if not chunk_count else None)
    return {
        "chunks": chunk_count,
        "episodes": episode_count,
        "target_model": target_model,
        "target_dimensions": dimensions,
        "estimated_tokens": tokens,
        "estimated_cost": cost,
        "budget_remaining": remaining,
        "exceeds_budget": cost is not None and remaining is not None and cost > remaining,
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
        # Drop the loaded vector first: comparing it with a new one of another
        # size (3072 -> 2048) raises in the change check on flush.
        session.expire(chunk, ["embedding"])
        chunk.embedding = embedding
        chunk.embedding_model = target_model
        chunk.embedding_dim = len(embedding)
        chunk.embedding_recipe = EMBEDDING_RECIPE


async def _reembed_loop(target_model: str) -> None:
    """The long-running worker: batched per episode, one commit per fetch batch."""
    logger.info("Re-embed: starting under %s", target_model)
    total_done = 0
    target_dim: int | None = None
    total = 0
    try:
        async with async_session() as session:
            config = await get_embedding_config(session)
            dimensions = config.request_dimensions if config.model == target_model else None
            target_dim = config.dimensions if config.model == target_model else None
            total = await _count_pending(session, target_model, target_dim)
            now = datetime.now(UTC).isoformat()
            previous_status = await session.get(Setting, STATUS_KEY)
            if not (previous_status and previous_status.value == "paused"):
                await _set_setting(session, STARTED_AT_KEY, now)
            await _set_setting(session, RUN_STARTED_AT_KEY, now)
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
            await _clear_previous_if_done(target_model)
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
                        _pending_select(
                            TranscriptChunk,
                            Episode,
                            Podcast.title,
                            Transcript.summary,
                            target_model=target_model,
                            target_dim=target_dim,
                        )
                        .order_by(
                            Episode.published_at.desc().nulls_last(),
                            TranscriptChunk.transcript_id,
                            TranscriptChunk.chunk_index,
                        )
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
        await _clear_previous_if_done(target_model)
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
            await _set_setting(session, MESSAGE_KEY, f"Re-embed failed: {e}"[:500])
            await session.commit()
        await _refresh_progress(target_model, target_dim, total)


async def _clear_previous_if_done(target_model: str) -> None:
    async with async_session() as session:
        config = await get_embedding_config(session)
        if config.model != target_model or await _count_pending(session, config.model, config.dimensions):
            return
    await cutover.clear_previous()


async def _refresh_progress(target_model: str, target_dim: int | None, total: int) -> None:
    """After a mid-batch failure earlier episodes of the batch may be committed: recount."""
    try:
        async with async_session() as session:
            remaining = await _count_pending(session, target_model, target_dim)
            await _set_setting(session, PROGRESS_KEY, f"{max(total - remaining, 0)}/{total}")
            await session.commit()
    except Exception:
        logger.exception("Re-embed: could not refresh progress")


def _target_signature(config) -> str:
    return f"{config.model}|{config.dimensions}|{EMBEDDING_RECIPE}"


async def confirm_target(session) -> None:
    """Record the target the admin just confirmed (settings save or start)."""
    await _set_setting(session, CONFIRMED_KEY, _target_signature(await get_embedding_config(session)))
    await _set_setting(session, MESSAGE_KEY, "")


async def resume_if_paused() -> dict | None:
    """Resume a budget-paused run once the cap allows (called from the sync_due tick).

    Only toward the confirmed target; an interrupted run (restart) is never auto-started."""
    async with async_session() as session:
        status = await session.get(Setting, STATUS_KEY)
        if not status or status.value != "paused" or await costs.budget_reached(session):
            return None
        config = await get_embedding_config(session)
        confirmed = await session.get(Setting, CONFIRMED_KEY)
        if not confirmed or confirmed.value != _target_signature(config):
            await _set_setting(
                session, MESSAGE_KEY, "The embedding config changed since it was confirmed: confirm with Resume."
            )
            await session.commit()
            return None
    logger.info("Re-embed: budget available again, resuming")
    return await trigger_reembed(config.model)


def is_running() -> bool:
    return bool(_current_task and not _current_task.done())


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
    # A paused, interrupted or failed run has no task: cancelling just ends it.
    async with async_session() as session:
        status = await session.get(Setting, STATUS_KEY)
        if status and status.value in ("running", "paused", "error"):
            status.value = "idle"
            await session.commit()
            return {"cancelled": True}
    return {"cancelled": False}
