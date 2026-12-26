import math
import re
import unicodedata
from typing import Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.topic import EpisodeTopic
from app.models.transcript import Transcript, TranscriptChunk
from app.services.costs import ensure_budget_available
from app.services.episode_reset import reset_episode
from app.services.queue_manager import episode_queue
from app.services.summarize import generate_summary
from app.services.transcript_quality import detect_text_language

router = APIRouter(prefix="/api/episodes", tags=["episodes"])


def _serialize_episode(
    e: Episode,
    queued_ids: set[str],
    podcast_title: str | None = None,
    char_count: int | None = None,
) -> dict:
    # word_count: char_count includes spaces; average ~5.5 chars per word in
    # speech transcripts (English ~4.5 letter word + 1 space).
    word_count = round(char_count / 5.5) if char_count else None
    return {
        "id": str(e.id),
        "podcast_id": str(e.podcast_id),
        "podcast_title": podcast_title,
        "title": e.title,
        "description": e.description,
        "duration_seconds": e.duration_seconds,
        "published_at": e.published_at.isoformat() if e.published_at else None,
        "status": e.status,
        "error_message": e.error_message,
        "retry_count": e.retry_count,
        "next_retry_at": e.next_retry_at.isoformat() if e.next_retry_at else None,
        "queue_hold_at": e.queue_hold_at.isoformat() if e.queue_hold_at else None,
        "model_used": e.model_used,
        "processing_seconds": e.processing_seconds,
        "cost": e.cost,
        "media_type": e.media_type,
        "abs_item_id": e.abs_item_id,
        "abs_episode_id": e.abs_episode_id,
        "chapter_index": e.chapter_index,
        "queued": str(e.id) in queued_ids,
        "transcript_char_count": char_count,
        "transcript_word_count": word_count,
    }


@router.get("")
async def list_episodes(
    podcast_id: UUID | None = None,
    podcast_ids: str | None = None,
    status: str | None = None,
    media_type: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    ids = []
    if podcast_ids is not None and podcast_ids.strip() != "":
        try:
            ids = [UUID(item.strip()) for item in podcast_ids.split(",") if item.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid UUID in podcast_ids") from exc
    return await list_episodes_query(db, ids or None, podcast_id, status, media_type, limit, offset)


async def list_episodes_query(
    db: AsyncSession,
    ids: list[UUID] | None,
    podcast_id: UUID | None,
    status: str | None,
    media_type: str | None,
    limit: int,
    offset: int,
) -> list[dict]:
    """List episodes. ids=None means all podcasts; [] means no results."""
    if ids is not None and not ids:
        return []

    # Always join Podcast (title) and LEFT JOIN Transcript (transcript stats).
    # Consolidates the two former code paths into one consistent query shape.
    query = (
        select(
            Episode,
            Podcast.title.label("podcast_title"),
            func.char_length(Transcript.full_text).label("char_count"),
        )
        .join(Podcast, Podcast.id == Episode.podcast_id)
        .outerjoin(Transcript, Transcript.episode_id == Episode.id)
    )

    if ids:
        query = query.where(Episode.podcast_id.in_(ids))
    if podcast_id:
        query = query.where(Episode.podcast_id == podcast_id)
    if status:
        # Comma-separated list; "processing" expands to the in-flight states.
        # Unknown values are not rejected, they simply match nothing.
        statuses: set[str] = set()
        for s in (item.strip() for item in status.split(",")):
            if s == "processing":
                statuses.update(["downloading", "transcribing", "summarizing", "indexing"])
            elif s:
                statuses.add(s)
        query = query.where(Episode.status.in_(statuses))
    if media_type:
        query = query.where(Episode.media_type == media_type)
    query = query.order_by(Episode.published_at.desc())
    if offset:
        query = query.offset(offset)
    query = query.limit(limit)

    result = await db.execute(query)
    queued_ids = {str(eid) for eid in episode_queue.get_queued_ids()}
    rows = result.all()
    return [_serialize_episode(row.Episode, queued_ids, row.podcast_title, row.char_count) for row in rows]


@router.get("/quality-stats")
async def quality_stats(db: AsyncSession = Depends(get_db)):
    """Per-podcast WPM quality summary for all podcasts with at least one ready episode."""
    sql = text(
        """
        SELECT
            p.id::text AS podcast_id,
            p.title AS podcast_title,
            COUNT(e.id) FILTER (WHERE e.status = 'ready') AS transcribed,
            ROUND(
                AVG(
                    char_length(t.full_text) * 60.0 / (5.5 * e.duration_seconds)
                ) FILTER (WHERE e.status = 'ready' AND e.duration_seconds > 0 AND t.full_text IS NOT NULL)
            )::int AS avg_wpm,
            COUNT(e.id) FILTER (
                WHERE e.status = 'ready'
                  AND e.duration_seconds > 0
                  AND t.full_text IS NOT NULL
                  AND char_length(t.full_text) * 60.0 / (5.5 * e.duration_seconds) < 80
            ) AS below_80,
            COUNT(e.id) FILTER (
                WHERE e.status = 'ready'
                  AND e.duration_seconds > 0
                  AND t.full_text IS NOT NULL
                  AND char_length(t.full_text) * 60.0 / (5.5 * e.duration_seconds) < 120
            ) AS below_120
        FROM podcasts p
        LEFT JOIN episodes e ON e.podcast_id = p.id
        LEFT JOIN transcripts t ON t.episode_id = e.id
        GROUP BY p.id, p.title
        HAVING COUNT(e.id) FILTER (WHERE e.status = 'ready') > 0
        ORDER BY avg_wpm ASC NULLS LAST
        """
    )
    result = await db.execute(sql)
    rows = result.mappings().all()
    return [
        {
            "podcast_id": row["podcast_id"],
            "podcast_title": row["podcast_title"],
            "transcribed": row["transcribed"],
            "avg_wpm": row["avg_wpm"],
            "below_80": row["below_80"],
            "below_80_pct": round(row["below_80"] / row["transcribed"] * 100) if row["transcribed"] else 0,
            "below_120": row["below_120"],
            "below_120_pct": round(row["below_120"] / row["transcribed"] * 100) if row["transcribed"] else 0,
        }
        for row in rows
    ]


@router.get("/{episode_id}")
async def get_episode(episode_id: UUID, db: AsyncSession = Depends(get_db)):
    episode = await db.get(Episode, episode_id)
    if not episode:
        return {"error": "not found"}
    return await episode_detail(db, episode)


async def episode_detail(db: AsyncSession, episode: Episode) -> dict:
    episode_id = episode.id
    result = await db.execute(select(Transcript).where(Transcript.episode_id == episode_id))
    transcript = result.scalar_one_or_none()
    return {
        "id": str(episode.id),
        "podcast_id": str(episode.podcast_id),
        "title": episode.title,
        "description": episode.description,
        "duration_seconds": episode.duration_seconds,
        "published_at": episode.published_at.isoformat() if episode.published_at else None,
        "status": episode.status,
        "error_message": episode.error_message,
        "retry_count": episode.retry_count,
        "next_retry_at": episode.next_retry_at.isoformat() if episode.next_retry_at else None,
        "queue_hold_at": episode.queue_hold_at.isoformat() if episode.queue_hold_at else None,
        "model_used": episode.model_used,
        "processing_seconds": episode.processing_seconds,
        "cost": episode.cost,
        "transcript": {
            "full_text": transcript.full_text if transcript else None,
            "summary": transcript.summary if transcript else None,
            "detected_language": transcript.detected_language if transcript else None,
        }
        if transcript
        else None,
    }


@router.get("/{episode_id}/chunks")
async def get_episode_chunks(episode_id: UUID, db: AsyncSession = Depends(get_db)):
    return await episode_chunks(db, episode_id)


async def episode_chunks(db: AsyncSession, episode_id: UUID) -> list[dict]:
    result = await db.execute(select(Transcript).where(Transcript.episode_id == episode_id))
    transcript = result.scalar_one_or_none()
    if not transcript:
        return []
    chunks_result = await db.execute(
        select(TranscriptChunk)
        .where(TranscriptChunk.transcript_id == transcript.id)
        .order_by(TranscriptChunk.chunk_index)
    )
    chunks = chunks_result.scalars().all()
    return [
        {
            "chunk_index": c.chunk_index,
            "text": c.text,
            "start_time": c.start_time,
            "end_time": c.end_time,
        }
        for c in chunks
    ]


_EXPORT_MEDIA_TYPES = {
    "txt": "text/plain",
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "md": "text/markdown",
}
_ASCII_MAP = str.maketrans({"æ": "ae", "Æ": "AE", "ø": "o", "Ø": "O", "ß": "ss"})


def _export_filename(title: str, ext: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", (title or "").translate(_ASCII_MAP))
    ascii_title = ascii_title.encode("ascii", "ignore").decode()
    safe = re.sub(r"[^A-Za-z0-9.-]+", "_", ascii_title).strip("._") or "episode"
    full = f"{title or 'episode'}.{ext}"
    return f"attachment; filename=\"{safe[:150]}.{ext}\"; filename*=UTF-8''{quote(full, safe='')}"


def _cue_text(text) -> str:
    lines = [line.strip() for line in str(text or "").splitlines()]
    return "\n".join(line for line in lines if line)


def _timed_segments(segments) -> list[tuple[float, float, str]]:
    out = []
    for seg in segments if isinstance(segments, list) else []:
        if not isinstance(seg, dict):
            continue
        start, end = seg.get("start"), seg.get("end")
        text = _cue_text(seg.get("text"))
        if not text or not all(
            isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in (start, end)
        ):
            continue
        out.append((float(start), float(max(end, start)), text))
    return out


def _timestamp(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@router.get("/{episode_id}/export")
async def export_episode(
    episode_id: UUID,
    format: Literal["txt", "srt", "vtt", "md"] = Query(...),
    db: AsyncSession = Depends(get_db),
):
    episode = await db.get(Episode, episode_id)
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")
    result = await db.execute(select(Transcript).where(Transcript.episode_id == episode_id))
    transcript = result.scalar_one_or_none()
    if not transcript:
        raise HTTPException(status_code=404, detail="Transcript not found")

    full_text = (transcript.full_text or "").strip()
    if format in ("srt", "vtt"):
        segments = _timed_segments(transcript.timestamps_json)
        if not segments:
            raise HTTPException(status_code=422, detail="Transcript has no timed segments")
        if format == "srt":
            body = "".join(
                f"{i}\n{_timestamp(s, ',')} --> {_timestamp(e, ',')}\n{t}\n\n"
                for i, (s, e, t) in enumerate(segments, start=1)
            )
        else:
            body = "WEBVTT\n\n" + "".join(
                f"{_timestamp(s, '.')} --> {_timestamp(e, '.')}\n{t}\n\n" for s, e, t in segments
            )
    elif format == "md":
        podcast = await db.get(Podcast, episode.podcast_id)
        published = episode.published_at.date().isoformat() if episode.published_at else None
        meta = [x for x in (podcast.title if podcast else None, published) if x]
        parts = [f"# {episode.title}"]
        if meta:
            parts.append(" · ".join(meta))
        if transcript.summary:
            parts.append(f"## Summary\n\n{transcript.summary.strip()}")
        parts.append(f"## Transcript\n\n{full_text}")
        body = "\n\n".join(parts) + "\n"
    else:
        body = full_text + "\n"

    return Response(
        content=body.encode("utf-8"),
        media_type=f"{_EXPORT_MEDIA_TYPES[format]}; charset=utf-8",
        headers={"Content-Disposition": _export_filename(episode.title, format)},
    )


@router.post("/{episode_id}/reset")
async def reset_episode_route(
    episode_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    episode = await db.get(Episode, episode_id)
    if not episode:
        return {"error": "not found"}
    await reset_episode(db, episode)
    await db.commit()
    return {"status": "reset"}


class ResetBatchRequest(BaseModel):
    episode_ids: list[UUID] = Field(max_length=1000)
    hold: bool = True


@router.post("/reset-batch")
async def reset_batch(req: ResetBatchRequest, db: AsyncSession = Depends(get_db)):
    """Reset many episodes to `new`; by default held so nothing re-queues them automatically."""
    episodes = (await db.execute(select(Episode).where(Episode.id.in_(req.episode_ids)))).scalars().all()
    for episode in episodes:
        await reset_episode(db, episode, hold=req.hold)
    await db.commit()
    return {"reset": len(episodes)}


class RelabelRequest(BaseModel):
    episode_ids: list[UUID] = Field(max_length=1000)


@router.post("/relabel-languages")
async def relabel_languages(req: RelabelRequest, db: AsyncSession = Depends(get_db)):
    """Recompute the language label from the transcript text; re-summarize the ones that change."""
    rows = (await db.execute(select(Transcript).where(Transcript.episode_id.in_(req.episode_ids)))).scalars().all()
    changed = []
    for transcript in rows:
        language = detect_text_language(transcript.full_text or "")
        if language == transcript.detected_language:
            continue
        summary, _cost = await generate_summary(db, transcript.full_text, language)
        changed.append({"episode_id": str(transcript.episode_id), "from": transcript.detected_language, "to": language})
        transcript.detected_language = language
        transcript.summary = summary
    await db.commit()
    return {"checked": len(rows), "changed": changed}


@router.post("/{episode_id}/process")
async def process_episode_endpoint(episode_id: UUID, db: AsyncSession = Depends(get_db)):
    await ensure_budget_available(db)
    episode_queue.enqueue_episode(episode_id, force=True)
    return {"status": "enqueued"}


@router.post("/process-batch")
async def process_batch(data: dict, db: AsyncSession = Depends(get_db)):
    ids = data.get("ids", [])
    if not ids:
        return {"status": "no ids provided"}
    await ensure_budget_available(db)
    await episode_queue.enqueue_episodes(ids, force=True)
    return {"status": "enqueued", "count": len(ids)}


@router.post("/process-all-pending")
async def process_all_pending(db: AsyncSession = Depends(get_db)):
    await ensure_budget_available(db)
    count = await episode_queue.enqueue_all_pending(force=True)
    return {"status": "enqueued", "count": count}


class ResetTruncatedRequest(BaseModel):
    wpm_threshold: float = 120.0
    podcast_id: UUID | None = None
    dry_run: bool = False


@router.post("/reset-truncated")
async def reset_truncated(req: ResetTruncatedRequest, db: AsyncSession = Depends(get_db)):
    """Find ready episodes with WPM below threshold and reset them to 'new' for re-processing.

    Uses char_length(full_text) / 5.5 / (duration_seconds / 60) as the WPM proxy.
    Only targets episodes with status='ready' that have a transcript and duration.
    """
    # Identify candidate episodes: ready + has transcript + below WPM threshold
    candidate_query = (
        select(Episode.id, Episode.title, Podcast.title.label("podcast_title"))
        .join(Transcript, Transcript.episode_id == Episode.id)
        .join(Podcast, Podcast.id == Episode.podcast_id)
        .where(Episode.status == "ready")
        .where(Episode.duration_seconds > 0)
        .where(Transcript.full_text.is_not(None))
        .where(func.char_length(Transcript.full_text) * 60.0 / (5.5 * Episode.duration_seconds) < req.wpm_threshold)
    )
    if req.podcast_id:
        candidate_query = candidate_query.where(Episode.podcast_id == req.podcast_id)

    result = await db.execute(candidate_query)
    rows = result.all()
    episode_ids = [row[0] for row in rows]
    count = len(episode_ids)

    preview = [
        {
            "id": str(row[0]),
            "title": row[1],
            "podcast": row[2],
        }
        for row in rows[:10]
    ]

    if req.dry_run or not episode_ids:
        return {"affected": count, "dry_run": True, "preview": preview}

    # Bulk delete/reset — ordered to respect FK constraints:
    # 1. Remove stale topic assignments
    await db.execute(delete(EpisodeTopic).where(EpisodeTopic.episode_id.in_(episode_ids)))

    # 2. Get transcript IDs, then delete chunks, then transcripts
    tr_result = await db.execute(select(Transcript.id).where(Transcript.episode_id.in_(episode_ids)))
    transcript_ids = [r[0] for r in tr_result.all()]
    if transcript_ids:
        await db.execute(delete(TranscriptChunk).where(TranscriptChunk.transcript_id.in_(transcript_ids)))
        await db.execute(delete(Transcript).where(Transcript.id.in_(transcript_ids)))

    # 3. Reset episode fields
    await db.execute(
        update(Episode)
        .where(Episode.id.in_(episode_ids))
        .values(
            status="new",
            model_used=None,
            cost=None,
            processing_seconds=None,
            error_message=None,
        )
    )
    await db.commit()

    return {"affected": count, "dry_run": False, "preview": preview}
