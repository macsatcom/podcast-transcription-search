import logging

from sqlalchemy import select

from app.adapters.abs import ABSSourceAdapter, get_abs_adapter
from app.adapters.base import EpisodeMetadata
from app.database import async_session
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.source_config import SourceConfig
from app.services.queue_manager import episode_queue

logger = logging.getLogger(__name__)


async def poll_abs_source(source_config_id, adapter: ABSSourceAdapter | None = None) -> tuple[int, int]:
    """Discover new episodes for an ABS source. Returns (new, skipped); raises on failure.

    A shared adapter passed in by the caller is not closed here.
    """
    async with async_session() as session:
        config = await session.get(SourceConfig, source_config_id)
        if not config:
            raise LookupError(f"Source config {source_config_id} not found")

        podcast = await session.get(Podcast, config.podcast_id)
        if not podcast:
            raise LookupError(f"Podcast {config.podcast_id} not found for source config {config.id}")

        abs_item_id = config.url
        if not abs_item_id:
            raise ValueError(f"Source config {config.id} has no ABS item id")

        existing = {
            ep.guid: ep
            for ep in (await session.execute(select(Episode).where(Episode.podcast_id == podcast.id))).scalars()
        }
        # Unavailable episodes are not "known" so discovery re-checks them for audio.
        known_guids = {guid for guid, ep in existing.items() if ep.status != "unavailable"}

        if adapter is None:
            async with await get_abs_adapter(session) as own_adapter:
                result = await own_adapter.discover_new(abs_item_id, known_guids)
        else:
            result = await adapter.discover_new(abs_item_id, known_guids)

        new_episodes = []
        for meta in result.episodes:
            if podcast.cover_url is None and meta.cover_url:
                podcast.cover_url = meta.cover_url
            if podcast.abs_item_id is None:
                podcast.abs_item_id = abs_item_id
            if podcast.media_type is None:
                podcast.media_type = meta.media_type

            episode = existing.get(meta.guid)
            if episode is not None:
                episode.status = "new"
                episode.error_message = None
                episode.audio_url = meta.audio_url
            else:
                episode = _new_episode(podcast.id, meta, status="new")
                session.add(episode)
                existing[meta.guid] = episode
            new_episodes.append(episode)

        skipped = 0
        for guid, reason in result.skipped:
            skipped += 1
            episode = existing.get(guid)
            if episode is not None:
                episode.error_message = reason
                continue
            logger.warning("ABS poll: episode %s unavailable: %s", guid, reason)
            meta = result.skipped_meta.get(guid)
            if meta is not None:
                episode = _new_episode(podcast.id, meta, status="unavailable")
            else:
                episode = Episode(
                    podcast_id=podcast.id,
                    guid=guid,
                    title=guid,
                    audio_url="",
                    status="unavailable",
                    abs_item_id=abs_item_id,
                    abs_episode_id=guid,
                    media_type="podcast",
                )
            episode.error_message = reason
            session.add(episode)
            existing[guid] = episode

        await session.commit()

        if new_episodes and podcast.auto_process:
            try:
                await episode_queue.enqueue_episodes([str(ep.id) for ep in new_episodes])
                logger.info("ABS poll: enqueued %d new episodes for %s", len(new_episodes), podcast.title)
            except Exception:
                logger.exception("ABS poll: failed to enqueue new episodes for %s", podcast.title)

    return len(new_episodes), skipped


def _new_episode(podcast_id, meta: EpisodeMetadata, status: str) -> Episode:
    return Episode(
        podcast_id=podcast_id,
        guid=meta.guid,
        title=meta.title,
        description=meta.description,
        audio_url=meta.audio_url,
        duration_seconds=meta.duration_seconds,
        published_at=meta.published_at,
        status=status,
        abs_item_id=meta.abs_item_id,
        abs_episode_id=meta.abs_episode_id,
        chapter_index=meta.chapter_index,
        media_type=meta.media_type,
    )
