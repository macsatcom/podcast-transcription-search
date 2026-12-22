"""Saved-search alerts: re-run each saved search against a newly ready episode.

Cost: semantic/auto searches embed the query once per saved search per
episode-ready event (searcher has no precomputed-vector input). Like all
query-time embeddings these are not written to the cost ledger. Rerank is
disabled. The usual semantic_distance_threshold applies, so a semantic "hit"
means a chunk within the threshold, not merely "the only episode in scope".
During an embedding cutover, a semantic/auto search makes 2 query embeds
(old and new config) per search per episode.

The notified episode id is recorded atomically before notifying, so concurrent
or repeated checks notify at most once per (search, episode).
"""

import logging
import uuid

from sqlalchemy import select, text

from app.database import async_session
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.saved_search import SavedSearch
from app.models.transcript import Transcript
from app.services import notify
from app.services.hybrid import hybrid_search

logger = logging.getLogger(__name__)

NOTIFIED_IDS_CAP = 500
FTS_LANGUAGES = {"da": "danish", "en": "english"}
DEFAULT_FTS_LANGUAGE = "danish"

_RECORD_SQL = text(
    """
    UPDATE saved_searches
    SET last_notified_episode_ids = (
        SELECT COALESCE(jsonb_agg(v ORDER BY n), '[]'::jsonb)
        FROM jsonb_array_elements(last_notified_episode_ids || to_jsonb(CAST(:eid AS text)))
             WITH ORDINALITY AS t(v, n)
        WHERE n > jsonb_array_length(last_notified_episode_ids) + 1 - :cap
    )
    WHERE id = :sid AND NOT (last_notified_episode_ids @> jsonb_build_array(CAST(:eid AS text)))
    RETURNING id
    """
)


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


async def record_notified(session, search_id: uuid.UUID, eid: str) -> bool:
    """Append eid (trimmed to the last NOTIFIED_IDS_CAP) and commit; False if already recorded."""
    row = await session.execute(_RECORD_SQL, {"sid": search_id, "eid": eid, "cap": NOTIFIED_IDS_CAP})
    appended = row.first() is not None
    await session.commit()
    return appended


async def _check(episode_id: uuid.UUID) -> None:
    if not await notify.is_configured():
        return
    async with async_session() as session:
        searches = [
            (s.id, s.query, s.mode, list(s.podcast_ids), set(s.last_notified_episode_ids))
            for s in (await session.execute(select(SavedSearch).order_by(SavedSearch.created_at))).scalars()
        ]
        if not searches:
            return
        episode = await session.get(Episode, episode_id)
        if episode is None:
            return
        eid, pid, title = str(episode.id), str(episode.podcast_id), episode.title
        podcast = await session.get(Podcast, episode.podcast_id) if episode.podcast_id else None
        body = f"{podcast.title}: {title}" if podcast else title
        detected = await session.scalar(select(Transcript.detected_language).where(Transcript.episode_id == episode.id))
        language = FTS_LANGUAGES.get((detected or "").lower(), DEFAULT_FTS_LANGUAGE)
        await session.commit()

        for sid, query, mode, podcast_ids, notified in searches:
            if eid in notified or (podcast_ids and pid not in podcast_ids):
                continue
            try:
                async with session.begin_nested():
                    found = await hybrid_search(
                        session,
                        q=query,
                        nq="",
                        mode=mode,
                        language=language,
                        podcast_ids=None,
                        episode_ids=[eid],
                        media_type=None,
                        limit=1,
                        rerank_source="none",
                    )
                hit = bool(found["results"])
                if hit and not await record_notified(session, sid, eid):
                    continue
            except Exception as e:
                logger.warning("Saved search %s failed: %s", sid, notify.describe_error(e))
                await session.rollback()
                continue
            if hit:
                await notify.notify("saved_search_hit", f"Saved search: {query}", body)
            else:
                await session.commit()
