"""Unified sync path for scheduled and manual source polling.

Locks and sync state live in process memory: the app runs as a single process,
so an asyncio.Lock per source is enough to prevent concurrent syncs.
"""

import asyncio
import logging
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import and_, func, or_, select

from app.adapters.abs import get_abs_adapter
from app.adapters.rss import RSSSourceAdapter
from app.database import async_session
from app.models.source_config import SourceConfig
from app.services import abs_poller, notify, reembed, rss_poller
from app.services.queue_manager import episode_queue

logger = logging.getLogger(__name__)

BACKOFF_MINUTES = [5, 15, 60, 120]
SOURCE_FAILING_THRESHOLD = 3


@dataclass
class SyncResult:
    source_id: str
    status: Literal["ok", "error", "already_running"]
    new: int = 0
    skipped: int = 0
    error: str | None = None


_source_locks: defaultdict[uuid.UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
_sync_all_lock = asyncio.Lock()
_sync_state: dict = {"running": False, "started_at": None, "results": [], "error": None}


async def _poll(source_type: str, source_id: uuid.UUID, adapter) -> tuple[int, int]:
    if source_type == "rss":
        return await rss_poller.poll_feed(source_id, adapter=adapter)
    if source_type == "abs":
        return await abs_poller.poll_abs_source(source_id, adapter=adapter)
    raise ValueError(f"Unknown source type: {source_type}")


async def _record(source_id: uuid.UUID, result: SyncResult) -> None:
    now = datetime.now(UTC)
    async with async_session() as session:
        cfg = await session.get(SourceConfig, source_id)
        if not cfg:
            return
        cfg.last_polled_at = now
        if result.status == "ok":
            cfg.consecutive_failures = 0
            cfg.last_success_at = now
            cfg.next_retry_at = None
            cfg.last_result_new = result.new
            cfg.last_result_skipped = result.skipped
        else:
            cfg.consecutive_failures = (cfg.consecutive_failures or 0) + 1
            cfg.last_error = result.error
            cfg.last_error_at = now
            delay = BACKOFF_MINUTES[min(cfg.consecutive_failures - 1, len(BACKOFF_MINUTES) - 1)]
            cfg.next_retry_at = now + timedelta(minutes=delay)
        await session.commit()
        if result.status != "ok" and cfg.consecutive_failures == SOURCE_FAILING_THRESHOLD:
            notify.spawn(notify.source_failing(cfg.podcast_id, cfg.consecutive_failures, result.error))


async def sync_source(source_id: uuid.UUID, *, adapter=None) -> SyncResult:
    lock = _source_locks[source_id]
    if lock.locked():
        return SyncResult(source_id=str(source_id), status="already_running")
    async with lock:
        async with async_session() as session:
            cfg = await session.get(SourceConfig, source_id)
            source_type = cfg.source_type if cfg else None
        if source_type is None:
            return SyncResult(source_id=str(source_id), status="error", error="source not found")

        try:
            new, skipped = await _poll(source_type, source_id, adapter)
            result = SyncResult(source_id=str(source_id), status="ok", new=new, skipped=skipped)
        except Exception as e:
            logger.error("Sync failed for source %s: %s", source_id, e)
            result = SyncResult(source_id=str(source_id), status="error", error=str(e) or type(e).__name__)

        await _record(source_id, result)
        return result


async def sync_due_sources() -> list[SyncResult]:
    now = datetime.now(UTC)
    interval_elapsed = (
        SourceConfig.last_polled_at + func.make_interval(0, 0, 0, 0, 0, SourceConfig.poll_interval_minutes) <= now
    )
    async with async_session() as session:
        ids = (
            (
                await session.execute(
                    select(SourceConfig.id).where(
                        SourceConfig.enabled,
                        or_(
                            SourceConfig.next_retry_at <= now,
                            and_(
                                SourceConfig.next_retry_at.is_(None),
                                or_(SourceConfig.last_polled_at.is_(None), interval_elapsed),
                            ),
                        ),
                    )
                )
            )
            .scalars()
            .all()
        )

    results = [await sync_source(source_id) for source_id in ids]
    try:
        await reembed.resume_if_paused()
    except Exception:
        logger.exception("Failed to resume a budget-paused re-embed")
    # Safety net: pick up `new` episodes whose enqueue after commit failed.
    try:
        await episode_queue.enqueue_new_auto()
    except Exception:
        logger.exception("Failed to enqueue new auto-process episodes")
    return results


async def sync_all() -> list[SyncResult]:
    if _sync_all_lock.locked():
        return list(_sync_state["results"])
    async with _sync_all_lock:
        _sync_state.update(running=True, started_at=datetime.now(UTC).isoformat(), results=[], error=None)
        try:
            async with async_session() as session:
                sources = (
                    await session.execute(
                        select(SourceConfig.id, SourceConfig.source_type)
                        .where(SourceConfig.enabled)
                        .order_by(SourceConfig.created_at)
                    )
                ).all()

            results: list[SyncResult] = []
            async with async_session() as session:
                abs_adapter = await get_abs_adapter(session)
            async with abs_adapter:
                adapters = {"rss": RSSSourceAdapter(), "abs": abs_adapter}
                for source_id, source_type in sources:
                    result = await sync_source(source_id, adapter=adapters.get(source_type))
                    results.append(result)
                    _sync_state["results"].append(asdict(result))
            return results
        finally:
            _sync_state["running"] = False


def get_sync_state() -> dict:
    return {
        "running": _sync_state["running"],
        "started_at": _sync_state["started_at"],
        "results": list(_sync_state["results"]),
        "error": _sync_state["error"],
    }


def record_sync_all_error(error: str) -> None:
    _sync_state["error"] = error
