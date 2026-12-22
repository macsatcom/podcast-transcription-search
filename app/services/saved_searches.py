"""Saved-search alerts: re-run each saved search against a newly ready episode.

Cost: semantic/auto searches embed the query once per saved search per
episode-ready event (searcher has no precomputed-vector input). Like all
query-time embeddings these are not written to the cost ledger. Rerank is
disabled. The usual semantic_distance_threshold applies, so a semantic "hit"
means a chunk within the threshold, not merely "the only episode in scope".
"""

import logging
import uuid

from sqlalchemy import select

from app.database import async_session
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.saved_search import SavedSearch
from app.services import notify
from app.services.hybrid import hybrid_search

logger = logging.getLogger(__name__)

NOTIFIED_IDS_CAP = 500
FTS_LANGUAGE = "danish"


def cap_ids(ids: list[str]) -> list[str]:
    return ids[-NOTIFIED_IDS_CAP:]


def schedule_check(episode_id: uuid.UUID) -> None:
    """Fire-and-forget; never raises into the pipeline."""
    try:
        notify.spawn(check_episode(episode_id))
    except Exception as e:
        logger.warning("Saved-search check not scheduled: %r", e)


async def check_episode(episode_id: uuid.UUID) -> None:
    try:
        await _check(episode_id)
    except Exception as e:
        logger.warning("Saved-search check failed: %s", notify.describe_error(e))


async def _check(episode_id: uuid.UUID) -> None:
    async with async_session() as session:
        searches = (await session.execute(select(SavedSearch).order_by(SavedSearch.created_at))).scalars().all()
        if not searches:
            return
        if not await notify._get_url():
            return
        episode = await session.get(Episode, episode_id)
        if episode is None:
            return
        podcast = await session.get(Podcast, episode.podcast_id) if episode.podcast_id else None
        eid = str(episode.id)
        for search in searches:
            if eid in search.last_notified_episode_ids:
                continue
            if search.podcast_ids and str(episode.podcast_id) not in search.podcast_ids:
                continue
            try:
                found = await hybrid_search(
                    session,
                    q=search.query,
                    nq="",
                    mode=search.mode,
                    language=FTS_LANGUAGE,
                    podcast_ids=None,
                    episode_ids=[eid],
                    media_type=None,
                    limit=1,
                    rerank_source="none",
                )
            except Exception as e:
                await session.rollback()
                logger.warning("Saved search %s failed: %s", search.id, notify.describe_error(e))
                continue
            if not found["results"]:
                continue
            await notify.notify(
                "saved_search_hit",
                f"Saved search: {search.query}",
                f"{podcast.title if podcast else ''}: {episode.title}".lstrip(": "),
            )
            search.last_notified_episode_ids = cap_ids([*search.last_notified_episode_ids, eid])
            await session.commit()
