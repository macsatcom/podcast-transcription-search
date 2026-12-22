import logging

from sqlalchemy import select

from app.adapters.abs import ABSSourceAdapter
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

        if adapter is None:
            async with ABSSourceAdapter() as own_adapter:
                episodes_meta = await own_adapter.discover_new(abs_item_id)
        else:
            episodes_meta = await adapter.discover_new(abs_item_id)

        existing_guids = set(
            (await session.execute(select(Episode.guid).where(Episode.podcast_id == podcast.id))).scalars()
        )

        new_episodes = []
        for meta in episodes_meta:
            if meta.guid in existing_guids:
                continue
            existing_guids.add(meta.guid)

            if podcast.cover_url is None and meta.cover_url:
                podcast.cover_url = meta.cover_url
            if podcast.abs_item_id is None:
                podcast.abs_item_id = abs_item_id
            if podcast.media_type is None:
                podcast.media_type = meta.media_type

            episode = Episode(
                podcast_id=podcast.id,
                guid=meta.guid,
                title=meta.title,
                description=meta.description,
                audio_url=meta.audio_url,
                duration_seconds=meta.duration_seconds,
                published_at=meta.published_at,
                status="new",
                abs_item_id=meta.abs_item_id,
                abs_episode_id=meta.abs_episode_id,
                chapter_index=meta.chapter_index,
                media_type=meta.media_type,
            )
            session.add(episode)
            new_episodes.append(episode)

        await session.commit()

        if new_episodes and podcast.auto_process:
            await episode_queue.enqueue_episodes([str(ep.id) for ep in new_episodes])
            logger.info("ABS poll: enqueued %d new episodes for %s", len(new_episodes), podcast.title)

    # Task 7 reports real skipped counts.
    return len(new_episodes), 0
