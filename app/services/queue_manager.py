import asyncio
import itertools
import logging
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select, update

from app.config import settings
from app.database import async_session
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.services.costs import budget_reached
from app.services.pipeline import (
    RETRY_DELAYS,
    STAGE_TIMEOUTS,
    TRANSIENT_PREFIXES,
    final_failure_notice,
    mark_failed,
    process_episode,
    send_final_failure_notices,
)
from app.services.settings_service import get_max_concurrent_processing

logger = logging.getLogger(__name__)

RUNNING_STATUSES = {"downloading", "transcribing", "summarizing", "indexing"}
STALE_TIMEOUT_MINUTES = max(STAGE_TIMEOUTS.values()) // 60 + 10

# Lower runs first. Manual = every force=True user action; auto = polls, retries, recovery.
PRIORITY_MANUAL = 0
PRIORITY_AUTO = 10


def is_retry_eligible(episode: Episode, now: datetime) -> bool:
    """Whether an `error` episode may be re-run automatically (bounded, transient only)."""
    return (
        (episode.retry_count or 0) <= len(RETRY_DELAYS)
        and episode.next_retry_at is not None
        and episode.next_retry_at <= now
        and (episode.error_message or "").startswith(TRANSIENT_PREFIXES)
    )


def _mark_interrupted(episode: Episode, notices: list[tuple]) -> None:
    stage = episode.status
    if mark_failed(episode, f"timeout: interrupted during {stage}", transient=True):
        notices.append(final_failure_notice(episode))


class EpisodeQueue:
    def __init__(self):
        # Entries are (priority, seq, episode_id); seq keeps FIFO order within a priority.
        self._queue: asyncio.PriorityQueue[tuple[int, int, str]] = asyncio.PriorityQueue()
        self._seq = itertools.count()
        # Live priority and seq per queued id. An upgrade pushes a second entry; any entry
        # whose seq no longer matches is stale (priority alone can't tell a re-enqueue apart).
        self._queued_priority: dict[str, int] = {}
        self._queued_seq: dict[str, int] = {}
        # Target worker count; concurrent paid runs are bounded by it. None until start() reads the DB.
        # Workers at an index >= the target exit before taking more work (see resize()).
        self._worker_count: int | None = None
        self._workers: dict[int, asyncio.Task] = {}
        self._running = False
        self._currently_processing: dict[str, str] = {}
        self._enqueued_ids: set[str] = set()
        # Ids a user explicitly asked to (re)process; they bypass the auto-retry policy.
        self._forced_ids: set[str] = set()
        # Ids already logged as held by the monthly budget; avoids a log line per tick.
        self._budget_held_ids: set[str] = set()
        # Ids removed by the user whose DB hold is still being written; treated as held.
        self._pending_hold: set[str] = set()
        # Ids removed after a worker claimed them but before their run started; the worker drops them.
        self._cancelled: set[str] = set()
        # Ids a worker has claimed but whose run has not started yet; removal cancels these.
        self._claimed: set[str] = set()

    def _enqueue(self, episode_id: str, priority: int) -> bool:
        """Queue an id, or move an already-queued id ahead if `priority` is higher. True if pushed."""
        eid = str(episode_id)
        if priority != PRIORITY_MANUAL and eid in self._pending_hold:
            return False
        if eid in self._enqueued_ids and self._queued_priority.get(eid, PRIORITY_AUTO) <= priority:
            return False
        self._enqueued_ids.add(eid)
        seq = next(self._seq)
        self._queued_priority[eid] = priority
        self._queued_seq[eid] = seq
        self._queue.put_nowait((priority, seq, eid))
        return True

    async def enqueue_episodes(self, episode_ids: list, force: bool = False):
        priority = PRIORITY_MANUAL if force else PRIORITY_AUTO
        added = 0
        for eid in episode_ids:
            eid_str = str(eid)
            if eid_str in self._currently_processing:
                continue
            if force:
                self._forced_ids.add(eid_str)
            if self._enqueue(eid_str, priority):
                added += 1
        if added:
            logger.info("Enqueued %d episodes for processing", added)

    def enqueue_episode(self, episode_id, force: bool = False):
        if str(episode_id) in self._currently_processing:
            return
        if force:
            self._forced_ids.add(str(episode_id))
        self._enqueue(str(episode_id), PRIORITY_MANUAL if force else PRIORITY_AUTO)

    async def enqueue_all_pending(self, limit: int = 500, force: bool = False) -> int:
        async with async_session() as session:
            result = await session.execute(
                select(Episode.id)
                # An explicit user action: held episodes are included (the worker lifts their hold).
                .where(Episode.status.in_(["new", "error"]))
                .order_by(Episode.created_at.asc())
                .limit(limit)
            )
            ids = [str(row[0]) for row in result.all()]
        if ids:
            await self.enqueue_episodes(ids, force=force)
        return len(ids)

    async def enqueue_retryable_errors(self, limit: int = 500) -> int:
        """Enqueue `error` episodes whose bounded auto-retry is due."""
        now = datetime.now(UTC)
        async with async_session() as session:
            if await self._budget_blocks_auto(session):
                return 0
            result = await session.execute(
                select(Episode)
                .where(
                    Episode.status == "error",
                    Episode.queue_hold_at.is_(None),
                    Episode.retry_count <= len(RETRY_DELAYS),
                    Episode.next_retry_at <= now,
                    or_(*(Episode.error_message.startswith(p) for p in TRANSIENT_PREFIXES)),
                )
                .order_by(Episode.next_retry_at.asc())
                .limit(limit)
            )
            ids = [str(ep.id) for ep in result.scalars().all() if is_retry_eligible(ep, now)]
        if ids:
            logger.info("Retrying %d episodes after transient errors", len(ids))
            await self.enqueue_episodes(ids)
        return len(ids)

    async def enqueue_new_auto(self, limit: int = 500) -> int:
        """Enqueue `new` episodes of auto_process podcasts; `error` episodes are left alone."""
        async with async_session() as session:
            if await self._budget_blocks_auto(session):
                return 0
            result = await session.execute(
                select(Episode.id)
                .join(Podcast, Podcast.id == Episode.podcast_id)
                .where(Episode.status == "new", Episode.queue_hold_at.is_(None), Podcast.auto_process)
                .order_by(Episode.created_at.asc())
                .limit(limit)
            )
            ids = [str(row[0]) for row in result.all()]
        if ids:
            await self.enqueue_episodes(ids)
        return len(ids)

    async def _budget_blocks_auto(self, session) -> bool:
        """At the cap, skip auto enqueueing (the worker hold is the real gate); below it, reset held-log state."""
        if await budget_reached(session):
            return True
        self._budget_held_ids.clear()
        return False

    async def _worker(self, worker_id: int):
        logger.info("Queue worker %d started", worker_id)
        try:
            await self._worker_loop(worker_id)
        finally:
            if self._workers.get(worker_id) is asyncio.current_task():
                del self._workers[worker_id]
        logger.info("Queue worker %d stopped", worker_id)

    def _over_target(self, worker_id: int) -> bool:
        return self._worker_count is not None and worker_id >= self._worker_count

    async def _worker_loop(self, worker_id: int):
        while self._running and not self._over_target(worker_id):
            try:
                entry = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            if self._over_target(worker_id):
                # Shrunk while waiting: hand the entry (same seq, still live) back to the remaining workers.
                self._queue.put_nowait(entry)
                return
            _, seq, episode_id = entry

            if episode_id not in self._enqueued_ids or self._queued_seq.get(episode_id) != seq:
                # Superseded by a higher-priority entry for the same id, or already taken/cleared.
                continue
            self._enqueued_ids.discard(episode_id)
            self._queued_priority.pop(episode_id, None)
            self._queued_seq.pop(episode_id, None)
            forced = episode_id in self._forced_ids
            self._forced_ids.discard(episode_id)
            if episode_id in self._currently_processing:
                # Re-enqueued before the first run committed a running status; never pay twice.
                continue
            # Claim before the first await so no other worker can start the same id.
            self._currently_processing[episode_id] = ""
            self._claimed.add(episode_id)

            try:
                async with async_session() as session:
                    episode = await session.get(Episode, episode_id)
                    if not episode or episode_id in self._cancelled:
                        continue
                    if episode.status not in ("new", "error"):
                        continue
                    held = episode.queue_hold_at is not None or episode_id in self._pending_hold
                    if held and not forced:
                        # Removed by the user after an automatic path queued it; only a manual run lifts the hold.
                        continue
                    # Before any retry/forced bookkeeping, so a held run consumes no retry budget.
                    # Held rows keep their status; the regular ticks enqueue them again later.
                    if await budget_reached(session):
                        if episode_id not in self._budget_held_ids:
                            self._budget_held_ids.add(episode_id)
                            if await self._requeued_automatically(session, episode):
                                logger.info("Monthly budget reached: holding episode %s", episode_id)
                            else:
                                logger.warning(
                                    "Monthly budget reached: dropped episode %s; it is not re-queued "
                                    "automatically, queue it again after the cap is lifted",
                                    episode_id,
                                )
                        continue
                    self._budget_held_ids.clear()
                    if episode_id in self._cancelled:
                        # Removed while claimed: keep the hold and the retry fields untouched.
                        continue
                    if forced:
                        episode.retry_count = 0
                        episode.next_retry_at = None
                        episode.queue_hold_at = None
                        await session.commit()
                    elif episode.status == "error" and not is_retry_eligible(episode, datetime.now(UTC)):
                        # Stale duplicate (or not yet due): only the retry policy or a user may re-run errors.
                        continue
                    if episode_id in self._cancelled:
                        continue
                    _ = episode.title
                    self._currently_processing[episode_id] = episode.title
                    self._claimed.discard(episode_id)

                await process_episode(episode_id)

            except Exception:
                logger.exception("Worker %d: unhandled error for %s", worker_id, episode_id)
            finally:
                self._currently_processing.pop(episode_id, None)
                self._cancelled.discard(episode_id)
                self._claimed.discard(episode_id)

    @staticmethod
    async def _requeued_automatically(session, episode: Episode) -> bool:
        """Whether the regular ticks (enqueue_new_auto / enqueue_retryable_errors) will pick this up again."""
        if episode.queue_hold_at is not None:
            return False
        if episode.status == "new":
            podcast = await session.get(Podcast, episode.podcast_id)
            return bool(podcast and podcast.auto_process)
        return (
            (episode.retry_count or 0) <= len(RETRY_DELAYS)
            and episode.next_retry_at is not None
            and (episode.error_message or "").startswith(TRANSIENT_PREFIXES)
        )

    async def start(self):
        if self._running:
            return
        self._running = True

        async with async_session() as session:
            result = await session.execute(select(Episode).where(Episode.status.in_(RUNNING_STATUSES)))
            interrupted = result.scalars().all()
            notices: list[tuple] = []
            for ep in interrupted:
                _mark_interrupted(ep, notices)
            await session.commit()
        send_final_failure_notices(notices)
        if interrupted:
            logger.info("Marked %d interrupted episodes as error (retry budget applies)", len(interrupted))
        await self._requeue()

        if self._worker_count is None:
            async with async_session() as session:
                self._worker_count = await get_max_concurrent_processing(session)
        self._spawn_workers()
        logger.info("EpisodeQueue started with %d workers", self._worker_count)

    def _spawn_workers(self):
        for i in range(self._worker_count):
            # A worker still finishing its run after a shrink keeps its slot and simply carries on.
            if i not in self._workers or self._workers[i].done():
                self._workers[i] = asyncio.create_task(self._worker(i))

    def resize(self, n: int):
        """Change the worker count live. Shrinking never cancels running episodes."""
        n = max(1, n)
        self._worker_count = n
        if self._running:
            self._spawn_workers()
        logger.info("EpisodeQueue resized to %d workers", n)

    async def stop(self):
        self._running = False
        workers = list(self._workers.values())
        for w in workers:
            w.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._workers = {}
        logger.info("EpisodeQueue stopped")

    async def stale_check(self):
        cutoff = datetime.now(UTC) - timedelta(minutes=STALE_TIMEOUT_MINUTES)
        async with async_session() as session:
            result = await session.execute(
                select(Episode).where(
                    Episode.status.in_(RUNNING_STATUSES),
                    func.coalesce(Episode.updated_at, Episode.created_at) < cutoff,
                )
            )
            stale = result.scalars().all()
            stale = [ep for ep in stale if str(ep.id) not in self._currently_processing]
            if stale:
                notices: list[tuple] = []
                for ep in stale:
                    _mark_interrupted(ep, notices)
                await session.commit()
                send_final_failure_notices(notices)
                logger.info(
                    "Stale check: marked %d episodes stuck > %d min as error (retry budget applies)",
                    len(stale),
                    STALE_TIMEOUT_MINUTES,
                )
        await self._requeue()

    async def _requeue(self):
        """Re-queue stranded auto-process work and due transient retries.

        Interrupted runs are durable `error` rows, so they come back only via the
        retry policy. Deliberately not enqueue_all_pending(): that would also start
        every `new` episode of podcasts the user has not set to auto-process.
        """
        await self.enqueue_new_auto()
        await self.enqueue_retryable_errors()

    def get_queued_ids(self) -> list[str]:
        """Queued ids in processing order: manual first, then FIFO within each priority."""
        return sorted(
            self._enqueued_ids,
            key=lambda eid: (self._queued_priority.get(eid, PRIORITY_AUTO), self._queued_seq.get(eid, 0)),
        )

    def is_manual(self, episode_id: str) -> bool:
        return self._queued_priority.get(episode_id, PRIORITY_AUTO) == PRIORITY_MANUAL

    def remove(self, episode_ids: list) -> int:
        """Synchronously drop ids from the queue; their heap entries go stale and the worker skips them.

        An id a worker has claimed but not yet started (in _claimed) is cancelled instead.
        Ids already running are left alone. Returns how many were removed.
        """
        removed = 0
        for eid in map(str, episode_ids):
            if eid in self._currently_processing:
                if eid in self._claimed and eid not in self._cancelled:
                    self._cancelled.add(eid)
                    removed += 1
                continue
            if eid not in self._enqueued_ids:
                continue
            self._enqueued_ids.discard(eid)
            self._queued_priority.pop(eid, None)
            self._queued_seq.pop(eid, None)
            self._forced_ids.discard(eid)
            removed += 1
        return removed

    async def remove_and_hold(self, episode_ids: list) -> tuple[int, list[str]]:
        """User removal. Returns (removed, skipped_running).

        Memory removal and _pending_hold happen before any await, so no worker or tick can
        slip in between; the DB hold is written afterwards.
        """
        ids = list(dict.fromkeys(str(e) for e in episode_ids))
        claimed = self._claimed - self._cancelled
        removable = (self._enqueued_ids - set(self._currently_processing)) | claimed
        removed_ids = [eid for eid in ids if eid in removable]
        self.remove(removed_ids)
        skipped = [eid for eid in ids if eid not in removable and eid in self._currently_processing]
        await self._hold_pending(removed_ids)
        return len(removed_ids), skipped

    async def _hold_pending(self, ids: list[str]) -> None:
        self._pending_hold.update(ids)
        try:
            await self._hold(ids)
        finally:
            self._pending_hold.difference_update(ids)

    @staticmethod
    async def _hold(episode_ids: list[str]) -> None:
        uuids = []
        for eid in episode_ids:
            try:
                uuids.append(uuid.UUID(eid))
            except ValueError:
                continue
        if not uuids:
            return
        async with async_session() as session:
            await session.execute(update(Episode).where(Episode.id.in_(uuids)).values(queue_hold_at=func.now()))
            await session.commit()

    async def clear(self) -> int:
        """Remove every queued id, then hold it so automatic paths don't queue it again."""
        claimed = self._claimed - self._cancelled
        self._cancelled.update(claimed)
        dropped = list(self._enqueued_ids | claimed)
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._enqueued_ids.clear()
        self._queued_priority.clear()
        self._queued_seq.clear()
        self._forced_ids.clear()
        logger.info("Queue cleared — %d items removed and held", len(dropped))
        await self._hold_pending(dropped)
        return len(dropped)

    def status(self) -> dict:
        return {
            "running_count": len(self._currently_processing),
            "queue_size": len(self._enqueued_ids),
            "workers": self._worker_count if self._worker_count is not None else settings.max_concurrent_processing,
            "currently_processing": [
                {"episode_id": eid, "title": title} for eid, title in self._currently_processing.items()
            ],
        }


episode_queue = EpisodeQueue()
