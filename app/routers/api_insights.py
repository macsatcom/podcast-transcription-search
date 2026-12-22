import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.topic import EpisodeTopic, TopicCluster
from app.models.transcript import Transcript, TranscriptChunk
from app.services import cutover
from app.services.clustering import is_clustering_running, run_clustering
from app.services.embedder import get_embedding_config
from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.rag import ask_question
from app.services.searcher import _vector_literal

router = APIRouter(prefix="/api/insights", tags=["insights"])


@router.get("/topics")
async def list_topics(
    podcast_ids: str | None = Query(None, description="Comma-separated podcast IDs"),
    db: AsyncSession = Depends(get_db),
):
    pid_list = [pid for pid in podcast_ids.split(",") if pid] if podcast_ids else None
    return await list_topics_query(db, pid_list or None)


async def list_topics_query(db: AsyncSession, pid_list: list[str] | None) -> list[dict]:
    """pid_list=None means all podcasts; [] means no results."""
    if pid_list is not None and not pid_list:
        return []
    if pid_list:
        # Inner-join: only topics with at least one episode in the requested podcasts.
        query = (
            select(
                TopicCluster.id,
                TopicCluster.label,
                TopicCluster.description,
                TopicCluster.source,
                TopicCluster.representative_chunks,
                TopicCluster.created_at,
                func.count(func.distinct(EpisodeTopic.episode_id)).label("episode_count"),
            )
            .join(EpisodeTopic, EpisodeTopic.topic_id == TopicCluster.id)
            .join(Episode, Episode.id == EpisodeTopic.episode_id)
            .where(Episode.podcast_id.in_(pid_list))
        )
    else:
        query = select(
            TopicCluster.id,
            TopicCluster.label,
            TopicCluster.description,
            TopicCluster.source,
            TopicCluster.representative_chunks,
            TopicCluster.created_at,
            func.count(EpisodeTopic.episode_id).label("episode_count"),
        ).outerjoin(EpisodeTopic, EpisodeTopic.topic_id == TopicCluster.id)

    query = query.group_by(TopicCluster.id).order_by(func.count(EpisodeTopic.episode_id).desc())
    result = await db.execute(query)
    rows = result.all()

    return [
        {
            "id": str(r.id),
            "label": r.label,
            "description": r.description,
            "source": r.source,
            "representative_chunks": r.representative_chunks or [],
            "episode_count": r.episode_count,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.get("/topics/{topic_id}/episodes")
async def topic_episodes(
    topic_id: UUID,
    podcast_ids: str | None = Query(None),
    db: AsyncSession = Depends(get_db),
):
    pid_list = podcast_ids.split(",") if podcast_ids else None
    return await topic_episodes_query(db, topic_id, pid_list)


async def topic_episodes_query(
    db: AsyncSession, topic_id: UUID, pid_list: list[str] | None, ready_only: bool = False
) -> list[dict]:
    """pid_list=None means all podcasts; [] means no results."""
    if pid_list is not None and not pid_list:
        return []
    query = (
        select(Episode, EpisodeTopic.score, Podcast.title.label("podcast_title"))
        .join(EpisodeTopic, EpisodeTopic.episode_id == Episode.id)
        .join(Podcast, Podcast.id == Episode.podcast_id)
        .where(EpisodeTopic.topic_id == topic_id)
    )
    if pid_list:
        query = query.where(Episode.podcast_id.in_(pid_list))
    if ready_only:
        query = query.where(Episode.status == "ready")
    query = query.order_by(EpisodeTopic.score.desc()).limit(100)

    result = await db.execute(query)
    rows = result.all()

    return [
        {
            "id": str(r.Episode.id),
            "title": r.Episode.title,
            "podcast_title": r.podcast_title,
            "published_at": r.Episode.published_at.isoformat() if r.Episode.published_at else None,
            "score": round(r.score, 3),
        }
        for r in rows
    ]


@router.get("/comparison")
async def cross_series_comparison(
    podcast_ids: str | None = Query(None),
    db: AsyncSession = Depends(get_db),
):
    topic_query = select(TopicCluster.id, TopicCluster.label).order_by(TopicCluster.label)
    topics = (await db.execute(topic_query)).all()

    podcast_query = select(Podcast.id, Podcast.title).order_by(Podcast.title)
    if podcast_ids:
        podcast_query = podcast_query.where(Podcast.id.in_(podcast_ids.split(",")))
    podcasts = (await db.execute(podcast_query)).all()

    comparison = []
    for topic in topics:
        row = {"topic_id": str(topic.id), "topic": topic.label, "podcasts": {}}
        for p in podcasts:
            total = (
                await db.execute(select(func.count(Episode.id)).where(Episode.podcast_id == p.id))
            ).scalar_one() or 1
            matched = (
                await db.execute(
                    select(func.count(EpisodeTopic.episode_id))
                    .join(Episode, Episode.id == EpisodeTopic.episode_id)
                    .where(
                        EpisodeTopic.topic_id == topic.id,
                        Episode.podcast_id == p.id,
                    )
                )
            ).scalar_one() or 0
            row["podcasts"][str(p.id)] = {
                "title": p.title,
                "matched": matched,
                "total": total,
                "pct": round(matched / total * 100, 1),
            }
        comparison.append(row)

    return {
        "topics": comparison,
        "podcasts": [{"id": str(p.id), "title": p.title} for p in podcasts],
    }


@router.post("/rag")
async def rag_query(
    body: dict,
    db: AsyncSession = Depends(get_db),
):
    question = body.get("question", "").strip()
    podcast_ids = body.get("podcast_ids")
    if not question:
        return {"error": "question is required"}

    result = await ask_question(session=db, question=question, podcast_ids=podcast_ids)
    return result


@router.post("/clusters/refresh")
async def refresh_clusters(db: AsyncSession = Depends(get_db)):
    if await cutover.get_previous(db) is not None:
        return {"status": "skipped", "message": "Topics are available after re-embedding finishes."}
    if is_clustering_running():
        return {"status": "already_running"}
    asyncio.create_task(run_clustering())
    return {"status": "started"}


@router.post("/topics/create")
async def create_topic(body: dict, db: AsyncSession = Depends(get_db)):
    label = body.get("label", "").strip()
    if not label:
        return {"error": "label is required"}

    config = await get_embedding_config(db)
    api_key = await get_api_key(db)

    async with OpenRouterClient(api_key=api_key) as client:
        embedding = await client.embed(config.model, label, dimensions=config.request_dimensions)

    if len(embedding) != config.dimensions:
        raise HTTPException(
            status_code=502,
            detail=f"{config.model} returned a {len(embedding)}-dim embedding, expected {config.dimensions}",
        )

    topic = TopicCluster(label=label, embedding=embedding, source="manual")
    db.add(topic)
    await db.flush()

    topic_vec = _vector_literal(embedding)
    rows = await db.execute(
        select(Episode.id, func.avg(TranscriptChunk.embedding).label("avg_emb"))
        .join(Transcript, Transcript.episode_id == Episode.id)
        .join(TranscriptChunk, TranscriptChunk.transcript_id == Transcript.id)
        .where(TranscriptChunk.embedding.is_not(None))
        # Only chunks in the topic's space; averaging or comparing other dims would raise.
        .where(TranscriptChunk.embedding_model == config.model)
        .where(TranscriptChunk.embedding_dim == len(embedding))
        .group_by(Episode.id)
    )
    for r in rows.all():
        dist = await db.execute(
            select(text("1.0 - ((:topic_vec)::vector <=> :avg_vec)::float")).params(
                topic_vec=topic_vec, avg_vec=r.avg_emb
            )
        )
        score = dist.scalar_one()
        if score and score > 0.65:
            db.add(EpisodeTopic(topic_id=topic.id, episode_id=r.id, score=round(score, 3)))

    await db.commit()
    return {"id": str(topic.id), "label": label, "source": "manual"}


@router.delete("/topics/{topic_id}")
async def delete_topic(topic_id: UUID, db: AsyncSession = Depends(get_db)):
    topic = await db.get(TopicCluster, topic_id)
    if not topic:
        return {"error": "not found"}
    if topic.source != "manual":
        return {"error": "cannot delete auto-generated topics"}
    await db.delete(topic)
    await db.commit()
    return {"status": "deleted"}
