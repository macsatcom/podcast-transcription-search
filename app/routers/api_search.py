from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.services.hybrid import hybrid_search

router = APIRouter(prefix="/api/search", tags=["search"])


@router.get("")
async def search(
    q: str = Query("", description="Keyword search (FTS)"),
    nq: str = Query("", description="Natural language search (semantic)"),
    mode: str = Query("auto", description="Search mode: fts, semantic, or auto"),
    language: str = Query("danish", description="Language for FTS"),
    podcast_ids: str | None = Query(None, description="Comma-separated podcast IDs"),
    episode_ids: str | None = Query(None, description="Comma-separated episode IDs"),
    media_type: str | None = Query(None, description="Filter by media type (podcast, book)"),
    limit: int = Query(20, le=50),
    db: AsyncSession = Depends(get_db),
):
    pid_list = podcast_ids.split(",") if podcast_ids else None
    eid_list = episode_ids.split(",") if episode_ids else None
    return await run_search(db, q, nq, mode, language, pid_list, eid_list, media_type, limit)


async def run_search(
    db: AsyncSession,
    q: str,
    nq: str,
    mode: str,
    language: str,
    pid_list: list[str] | None,
    eid_list: list[str] | None,
    media_type: str | None,
    limit: int,
    ready_only: bool = False,
    rerank_source: str = "admin",
) -> dict:
    """Thin wrapper kept for the portal; pid_list=None means all podcasts, [] means no results."""
    return await hybrid_search(
        db,
        q=q,
        nq=nq,
        mode=mode,
        language=language,
        podcast_ids=pid_list,
        episode_ids=eid_list,
        media_type=media_type,
        limit=limit,
        ready_only=ready_only,
        rerank_source=rerank_source,
    )
