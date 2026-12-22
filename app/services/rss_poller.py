import logging

from sqlalchemy import select

from app.adapters.rss import RSSSourceAdapter
from app.database import async_session
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.source_config import SourceConfig
from app.services.queue_manager import episode_queue

logger = logging.getLogger(__name__)


async def poll_feed(source_config_id, adapter: RSSSourceAdapter | None = None) -> tuple[int, int]:
    """Discover new episodes for an RSS source. Returns (new, skipped); raises on failure."""
    async with async_session() as session:
        config = await session.get(SourceConfig, source_config_id)
        if not config:
            raise LookupError(f"Source config {source_config_id} not found")

        podcast = await session.get(Podcast, config.podcast_id)
        if not podcast:
            raise LookupError(f"Podcast {config.podcast_id} not found for source config {config.id}")

        episodes_meta = await (adapter or RSSSourceAdapter()).discover_new(config.url)

        existing_guids = set(
            (await session.execute(select(Episode.guid).where(Episode.podcast_id == podcast.id))).scalars()
        )

        new_episode_ids = []
        for meta in episodes_meta:
            if meta.guid in existing_guids:
                continue
            existing_guids.add(meta.guid)

            if podcast.cover_url is None and meta.cover_url:
                podcast.cover_url = meta.cover_url

            episode = Episode(
                podcast_id=podcast.id,
                guid=meta.guid,
                title=meta.title,
                description=meta.description,
                audio_url=meta.audio_url,
                duration_seconds=meta.duration_seconds,
                published_at=meta.published_at,
                status="new",
            )
            session.add(episode)
            await session.flush()
            new_episode_ids.append(episode.id)

        auto_process = podcast.auto_process
        await session.commit()

    if auto_process and new_episode_ids:
        try:
            await episode_queue.enqueue_episodes(new_episode_ids)
            logger.info("RSS poll: enqueued %d new episodes for podcast %s", len(new_episode_ids), podcast.id)
        except Exception:
            logger.exception("RSS poll: failed to enqueue new episodes for podcast %s", podcast.id)

    return len(new_episode_ids), 0
