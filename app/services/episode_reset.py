from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.episode import Episode
from app.models.topic import EpisodeTopic
from app.models.transcript import Transcript, TranscriptChunk


async def reset_episode(db: AsyncSession, episode: Episode, hold: bool = False) -> None:
    """Delete the transcript (chunks, topics) and set the episode back to `new`.

    hold=True keeps it out of every automatic queue path until processed manually.
    """
    # Remove stale topic assignments derived from this transcript.
    await db.execute(delete(EpisodeTopic).where(EpisodeTopic.episode_id == episode.id))
    result = await db.execute(select(Transcript).where(Transcript.episode_id == episode.id))
    transcript = result.scalar_one_or_none()
    if transcript:
        await db.execute(delete(TranscriptChunk).where(TranscriptChunk.transcript_id == transcript.id))
        await db.delete(transcript)
    episode.status = "new"
    episode.error_message = None
    episode.retry_count = 0
    episode.next_retry_at = None
    episode.queue_hold_at = func.now() if hold else None
    episode.model_used = None
    episode.processing_seconds = None
    episode.cost = None
