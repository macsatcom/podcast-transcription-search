"""Read-only API for public portals, scoped server-side to the portal's podcasts."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.episode import Episode
from app.models.portal import Portal
from app.models.transcript import Transcript
from app.routers.api_episodes import episode_chunks, list_episodes_query
from app.routers.api_insights import list_topics_query, topic_episodes_query
from app.routers.api_search import run_search
from app.services.rag import ask_question
from app.services.setting_keys import RERANK_PORTAL
from app.services.settings_service import SettingsService

router = APIRouter()

PUBLIC_EPISODE_FIELDS = (
    "id",
    "podcast_id",
    "podcast_title",
    "title",
    "description",
    "duration_seconds",
    "published_at",
    "media_type",
    "transcript_char_count",
    "transcript_word_count",
)


def _public_episode(item: dict) -> dict:
    return {k: item.get(k) for k in PUBLIC_EPISODE_FIELDS}


def scope_podcast_ids(portal_ids: list[str], requested: list[str] | None) -> list[str] | None:
    """Combine portal scope with a requested filter.

    Empty portal scope -> `requested` (all podcasts if None). Otherwise the
    intersection; an empty result `[]` means "no results".
    """
    if not portal_ids:
        return requested
    if requested is None:
        return list(portal_ids)
    wanted = {r.strip().lower() for r in requested if r and r.strip()}
    return [pid for pid in portal_ids if pid.lower() in wanted]


def _split(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    return items or None


async def get_portal_podcast_ids(request: Request, db: AsyncSession = Depends(get_db)) -> list[str]:
    state = request.app.state
    cached = getattr(state, "portal_podcast_ids", None)
    if cached is None:
        portal = await db.get(Portal, state.portal_id)
        cached = [str(p) for p in (portal.podcast_ids or [])] if portal else []
        state.portal_podcast_ids = cached
    return cached


def _in_scope(portal_ids: list[str], podcast_id) -> bool:
    return not portal_ids or str(podcast_id).lower() in {p.lower() for p in portal_ids}


def search_rate_limit() -> None:
    """Placeholder; each portal app overrides it with its own per-process limiter."""


def rag_rate_limit() -> None:
    """Placeholder; each portal app overrides it with its own per-process limiter."""


@router.get("/api/search", dependencies=[Depends(search_rate_limit)])
async def portal_search(
    q: str = Query(""),
    nq: str = Query(""),
    mode: str = Query("auto"),
    language: str = Query("danish"),
    podcast_ids: str | None = Query(None),
    episode_ids: str | None = Query(None),
    media_type: str | None = Query(None),
    limit: int = Query(20, le=50),
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    pid_list = scope_podcast_ids(portal_ids, _split(podcast_ids))
    allow_rerank = (await SettingsService(db).get_str(RERANK_PORTAL)).strip().lower() == "true"
    return await run_search(
        db,
        q,
        nq,
        mode,
        language,
        pid_list,
        _split(episode_ids),
        media_type,
        limit,
        ready_only=True,
        allow_rerank=allow_rerank,
    )


@router.get("/api/episodes")
async def portal_list_episodes(
    podcast_ids: str | None = None,
    media_type: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    scoped = scope_podcast_ids(portal_ids, _split(podcast_ids))
    ids: list[UUID] | None = None
    if scoped is not None:
        try:
            ids = [UUID(s) for s in scoped]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid UUID in podcast_ids") from exc
    rows = await list_episodes_query(db, ids, None, "ready", media_type, limit, offset)
    return [_public_episode(r) for r in rows]


async def _scoped_episode(db: AsyncSession, episode_id: UUID, portal_ids: list[str]) -> Episode:
    episode = await db.get(Episode, episode_id)
    if not episode or episode.status != "ready" or not _in_scope(portal_ids, episode.podcast_id):
        raise HTTPException(status_code=404, detail="not found")
    return episode


@router.get("/api/episodes/{episode_id}")
async def portal_get_episode(
    episode_id: UUID,
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    episode = await _scoped_episode(db, episode_id, portal_ids)
    transcript = (await db.execute(select(Transcript).where(Transcript.episode_id == episode.id))).scalar_one_or_none()
    return {
        "id": str(episode.id),
        "podcast_id": str(episode.podcast_id),
        "title": episode.title,
        "description": episode.description,
        "duration_seconds": episode.duration_seconds,
        "published_at": episode.published_at.isoformat() if episode.published_at else None,
        "media_type": episode.media_type,
        "transcript": {"full_text": transcript.full_text, "summary": transcript.summary} if transcript else None,
    }


@router.get("/api/episodes/{episode_id}/chunks")
async def portal_get_episode_chunks(
    episode_id: UUID,
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    await _scoped_episode(db, episode_id, portal_ids)
    return await episode_chunks(db, episode_id)


@router.get("/api/insights/topics")
async def portal_list_topics(
    podcast_ids: str | None = Query(None),
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    return await list_topics_query(db, scope_podcast_ids(portal_ids, _split(podcast_ids)))


@router.get("/api/insights/topics/{topic_id}/episodes")
async def portal_topic_episodes(
    topic_id: UUID,
    podcast_ids: str | None = Query(None),
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    return await topic_episodes_query(db, topic_id, scope_podcast_ids(portal_ids, _split(podcast_ids)), ready_only=True)


@router.post("/api/insights/rag", dependencies=[Depends(rag_rate_limit)])
async def portal_rag_query(
    body: dict,
    portal_ids: list[str] = Depends(get_portal_podcast_ids),
    db: AsyncSession = Depends(get_db),
):
    question = str(body.get("question", "")).strip()
    if not question:
        return {"error": "question is required"}
    requested = body.get("podcast_ids")
    requested_list = [str(p) for p in requested] if isinstance(requested, list) and requested else None
    scoped = scope_podcast_ids(portal_ids, requested_list)
    if scoped is not None and not scoped:
        return {"answer": "No transcripts are available in this portal's scope.", "sources": [], "low_confidence": True}
    return await ask_question(session=db, question=question, podcast_ids=scoped)
