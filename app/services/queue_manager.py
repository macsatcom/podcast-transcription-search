import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select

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

logger = logging.getLogger(__name__)

RUNNING_STATUSES = {"downloading", "transcribing", "summarizing", "indexing"}
STALE_TIMEOUT_MINUTES = max(STAGE_TIMEOUTS.values()) // 60 + 10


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
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        # Concurrent paid runs are bounded by the worker count.
        self._worker_count = settings.max_concurrent_processing
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._currently_processing: dict[str, str] = {}
        self._enqueued_ids: set[str] = set()
        # Ids a user explicitly asked to (re)process; they bypass the auto-retry policy.
        self._forced_ids: set[str] = set()
        # Ids already logged as held by the monthly budget; avoids a log line per tick.
        self._budget_held_ids: set[str] = set()

    def _enqueue(self, episode_id: str):
        eid = str(episode_id)
        if eid not in self._enqueued_ids:
            self._enqueued_ids.add(eid)
            self._queue.put_nowait(eid)

    async def enqueue_episodes(self, episode_ids: list, force: bool = False):
        added = 0
        for eid in episode_ids:
            eid_str = str(eid)
            if eid_str in self._currently_processing:
                continue
            if force:
                self._forced_ids.add(eid_str)
            if eid_str not in self._enqueued_ids:
                self._enqueued_ids.add(eid_str)
                await self._queue.put(eid_str)
                added += 1
        if added:
            logger.info("Enqueued %d episodes for processing", added)

    def enqueue_episode(self, episode_id, force: bool = False):
        if str(episode_id) in self._currently_processing:
            return
        if force:
            self._forced_ids.add(str(episode_id))
        self._enqueue(str(episode_id))

    async def enqueue_all_pending(self, limit: int = 500, force: bool = False) -> int:
        async with async_session() as session:
            result = await session.execute(
                select(Episode.id)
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
            result = await session.execute(
                select(Episode)
                .where(
                    Episode.status == "error",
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
            result = await session.execute(
                select(Episode.id)
                .join(Podcast, Podcast.id == Episode.podcast_id)
                .where(Episode.status == "new", Podcast.auto_process)
                .order_by(Episode.created_at.asc())
                .limit(limit)
            )
            ids = [str(row[0]) for row in result.all()]
        if ids:
            await self.enqueue_episodes(ids)
        return len(ids)

    async def _worker(self, worker_id: int):
        logger.info("Queue worker %d started", worker_id)
        while self._running:
            try:
                episode_id = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except TimeoutError:
                continue

            self._enqueued_ids.discard(episode_id)
            forced = episode_id in self._forced_ids
            self._forced_ids.discard(episode_id)
            if episode_id in self._currently_processing:
                # Re-enqueued before the first run committed a running status; never pay twice.
                continue
            # Claim before the first await so no other worker can start the same id.
            self._currently_processing[episode_id] = ""

            try:
                async with async_session() as session:
                    episode = await session.get(Episode, episode_id)
                    if not episode:
                        continue
                    if episode.status not in ("new", "error"):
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
                    self._budget_held_ids.discard(episode_id)
                    if forced:
                        episode.retry_count = 0
                        episode.next_retry_at = None
                        await session.commit()
                    elif episode.status == "error" and not is_retry_eligible(episode, datetime.now(UTC)):
                        # Stale duplicate (or not yet due): only the retry policy or a user may re-run errors.
                        continue
                    _ = episode.title
                    self._currently_processing[episode_id] = episode.title

                await process_episode(episode_id)

            except Exception:
                logger.exception("Worker %d: unhandled error for %s", worker_id, episode_id)
            finally:
                self._currently_processing.pop(episode_id, None)

        logger.info("Queue worker %d stopped", worker_id)

    @staticmethod
    async def _requeued_automatically(session, episode: Episode) -> bool:
        """Whether the regular ticks (enqueue_new_auto / enqueue_retryable_errors) will pick this up again."""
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

        self._workers = [asyncio.create_task(self._worker(i)) for i in range(self._worker_count)]
        logger.info("EpisodeQueue started with %d workers", self._worker_count)

    async def stop(self):
        self._running = False
        for w in self._workers:
            w.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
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
        return list(self._enqueued_ids)

    def clear(self):
        # A user action: dropped ids keep their DB status (`new`/`error`). `new` rows of
        # auto-process podcasts are picked up again by enqueue_new_auto; others wait for
        # the user to queue them again, which is the point of clearing.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._enqueued_ids.clear()
        self._forced_ids.clear()
        logger.info("Queue cleared — all items removed")

    def status(self) -> dict:
        return {
            "running_count": len(self._currently_processing),
            "queue_size": self._queue.qsize(),
            "workers": self._worker_count,
            "currently_processing": [
                {"episode_id": eid, "title": title} for eid, title in self._currently_processing.items()
            ],
        }


episode_queue = EpisodeQueue()
