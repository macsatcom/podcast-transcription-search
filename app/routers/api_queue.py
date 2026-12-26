from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.database import get_db
from app.models.episode import Episode
from app.services.episode_reset import reset_episode
from app.services.queue_manager import RUNNING_STATUSES, episode_queue

router = APIRouter(prefix="/api", tags=["queue"])


def _serialize(episode: Episode) -> dict:
    return {
        "id": str(episode.id),
        "podcast_id": str(episode.podcast_id),
        "podcast_title": episode.podcast.title if episode.podcast else None,
        "title": episode.title,
        "status": episode.status,
        "error_message": episode.error_message,
        "retry_count": episode.retry_count,
        "next_retry_at": episode.next_retry_at.isoformat() if episode.next_retry_at else None,
        "queue_hold_at": episode.queue_hold_at.isoformat() if episode.queue_hold_at else None,
        "processing_seconds": episode.processing_seconds,
        "media_type": episode.media_type,
        "created_at": episode.created_at.isoformat() if episode.created_at else None,
    }


@router.get("/queue")
async def get_queue(db: AsyncSession = Depends(get_db)):
    total_query = select(Episode.status, func.count().label("cnt")).group_by(Episode.status)
    total_result = await db.execute(total_query)
    total_by_status = {row[0]: row[1] for row in total_result.all()}

    running_query = (
        select(Episode)
        .options(joinedload(Episode.podcast))
        .where(Episode.status.in_(RUNNING_STATUSES))
        .order_by(Episode.created_at.desc())
        .limit(50)
    )
    running_result = await db.execute(running_query)
    running = [_serialize(e) for e in running_result.scalars().all()]

    queued_ids = episode_queue.get_queued_ids()
    if queued_ids:
        shown_ids = queued_ids[:200]
        queued_query = select(Episode).options(joinedload(Episode.podcast)).where(Episode.id.in_(shown_ids))
        queued_result = await db.execute(queued_query)
        by_id = {str(e.id): e for e in queued_result.scalars().all()}
        queued = [
            {**_serialize(by_id[eid]), "manual": episode_queue.is_manual(eid)} for eid in shown_ids if eid in by_id
        ]
    else:
        queued = []

    error_query = (
        select(Episode)
        .options(joinedload(Episode.podcast))
        .where(Episode.status == "error")
        .order_by(Episode.created_at.desc())
        .limit(20)
    )
    error_result = await db.execute(error_query)
    error = [_serialize(e) for e in error_result.scalars().all()]

    done_query = (
        select(Episode)
        .options(joinedload(Episode.podcast))
        .where(Episode.status == "ready")
        .order_by(Episode.created_at.desc())
        .limit(50)
    )
    done_result = await db.execute(done_query)
    done = [_serialize(e) for e in done_result.scalars().all()]

    qm_status = episode_queue.status()

    return {
        "running": running,
        "queued": queued,
        "error": error,
        "done": done,
        "counts": {
            "running": qm_status["running_count"],
            "queued": len(queued_ids),
            "error": total_by_status.get("error", 0),
            "done": total_by_status.get("ready", 0),
            "new_total": total_by_status.get("new", 0),
        },
        "queue_manager": qm_status,
    }


class RemoveRequest(BaseModel):
    episode_ids: list[UUID] = Field(max_length=1000)


@router.post("/queue/remove")
async def remove_from_queue(body: RemoveRequest):
    removed, skipped = await episode_queue.remove_and_hold(body.episode_ids)
    return {"removed": removed, "skipped_running": skipped}


@router.post("/queue/clear")
async def clear_queue():
    removed = await episode_queue.clear()
    return {"status": "cleared", "removed": removed}


@router.post("/queue/reset-failed")
async def reset_failed(db: AsyncSession = Depends(get_db)):
    """Reset every failed episode to `new`, held: it waits until processed manually."""
    episodes = (await db.execute(select(Episode).where(Episode.status == "error"))).scalars().all()
    for episode in episodes:
        await reset_episode(db, episode, hold=True)
    await db.commit()
    return {"reset": len(episodes)}
