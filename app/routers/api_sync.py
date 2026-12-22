import asyncio
from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.podcast import Podcast
from app.models.source_config import SourceConfig
from app.services.sync import get_sync_state, sync_all, sync_source

router = APIRouter(prefix="/api", tags=["sync"])

# Held so the background run isn't garbage-collected mid-flight.
_sync_task: asyncio.Task | None = None


def _iso(dt):
    return dt.isoformat() if dt else None


@router.post("/sources/{source_id}/sync")
async def sync_one_source(source_id: UUID, db: AsyncSession = Depends(get_db)):
    if not await db.get(SourceConfig, source_id):
        raise HTTPException(status_code=404, detail="source not found")
    return asdict(await sync_source(source_id))


@router.post("/sync")
async def start_sync_all():
    global _sync_task
    if get_sync_state()["running"] or (_sync_task is not None and not _sync_task.done()):
        return JSONResponse({"status": "already_running"}, status_code=409)
    _sync_task = asyncio.create_task(sync_all())
    return JSONResponse({"status": "started"}, status_code=202)


@router.get("/sync/status")
async def sync_status(db: AsyncSession = Depends(get_db)):
    from app.main import scheduler

    job = scheduler.get_job("sync_due")
    rows = (
        await db.execute(
            select(SourceConfig, Podcast.title)
            .join(Podcast, Podcast.id == SourceConfig.podcast_id)
            .where(SourceConfig.enabled)
            .order_by(Podcast.title, SourceConfig.created_at)
        )
    ).all()
    return {
        **get_sync_state(),
        "next_scheduled_at": _iso(job.next_run_time if job else None),
        "sources": [
            {
                "id": str(cfg.id),
                "podcast_title": title,
                "source_type": cfg.source_type,
                "last_success_at": _iso(cfg.last_success_at),
                "last_error": cfg.last_error,
                "consecutive_failures": cfg.consecutive_failures or 0,
                "next_retry_at": _iso(cfg.next_retry_at),
            }
            for cfg, title in rows
        ],
    }
