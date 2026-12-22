"""Hybrid search: FTS + semantic fused with Reciprocal Rank Fusion.

Query-time embeddings and rerank calls are not tied to an episode, so no cost ledger rows are written here.
"""

import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.services import costs
from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.reranker import rerank
from app.services.searcher import search_fts, search_semantic
from app.services.setting_keys import RERANK_MODEL, RERANK_PORTAL
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)

RRF_K = 60
RERANK_CANDIDATES = 30
# Each rerank holds a DB connection for up to the rerank timeout; cap anonymous portal load.
PORTAL_RERANK_CONCURRENCY = 2
_portal_rerank_slots = asyncio.Semaphore(PORTAL_RERANK_CONCURRENCY)


def _searchable(text: str) -> bool:
    """Blank or punctuation-only input yields an empty tsquery and a useless embedding."""
    return any(ch.isalnum() for ch in text)


def rrf_fuse(fts: list[dict], semantic: list[dict], k: int = RRF_K) -> list[dict]:
    """Fuse on episode_id. "hybrid" only when found by both lists; the snippet comes from
    FTS (server-escaped, with <mark>) only if the FTS list actually contributed it."""
    merged: dict[str, dict] = {}
    sources: dict[str, set[str]] = {}
    for source, items in (("fts", fts), ("semantic", semantic)):
        for rank, item in enumerate(items, start=1):
            eid = item["episode_id"]
            contribution = 1 / (k + rank)
            existing = merged.get(eid)
            seen = sources.setdefault(eid, set())
            if existing is None:
                merged[eid] = {**item, "rrf_score": contribution}
            elif source in seen:
                existing["rrf_score"] += contribution
            else:
                fused = {**existing, **item, "snippet": existing.get("snippet")}
                fused["type"] = "hybrid"
                fused["rrf_score"] = existing["rrf_score"] + contribution
                merged[eid] = fused
            seen.add(source)
    return sorted(merged.values(), key=lambda r: r["rrf_score"], reverse=True)


def _empty_response() -> dict:
    return {"results": [], "total": 0, "threshold": None, "model": None, "candidate_count": 0, "reranked": False}


async def _maybe_rerank(db: AsyncSession, query: str, fused: list[dict], source: str) -> tuple[list[dict], bool]:
    settings = SettingsService(db)
    model = (await settings.get_str(RERANK_MODEL)).strip()
    if source == "none" or not model or len(fused) <= 1:
        return fused, False
    if await costs.budget_reached(db):
        return fused, False
    if source != "portal":
        return await _rerank_head(db, model, query, fused)
    if (await settings.get_str(RERANK_PORTAL)).strip().lower() != "true":
        return fused, False
    if _portal_rerank_slots.locked():
        return fused, False
    async with _portal_rerank_slots:
        return await _rerank_head(db, model, query, fused)


async def _rerank_head(db: AsyncSession, model: str, query: str, fused: list[dict]) -> tuple[list[dict], bool]:
    head, tail = fused[:RERANK_CANDIDATES], fused[RERANK_CANDIDATES:]
    try:
        async with OpenRouterClient(api_key=await get_api_key(db)) as client:
            reranked = await rerank(client, model, query, head)
    except Exception as exc:
        logger.warning("Rerank unavailable, keeping fused order: %r", exc)
        return fused, False
    return reranked + tail, reranked is not head


async def hybrid_search(
    db: AsyncSession,
    *,
    q: str,
    nq: str,
    mode: str,
    language: str,
    podcast_ids: list[str] | None,
    episode_ids: list[str] | None,
    media_type: str | None,
    limit: int,
    ready_only: bool = False,
    rerank_source: str = "admin",
) -> dict:
    """podcast_ids=None means all podcasts; [] means no results.

    rerank_source="none" never reranks; "portal" reranks only when rerank_portal is on and a portal slot is free."""
    if podcast_ids is not None and not podcast_ids:
        return _empty_response()

    pool = max(limit, RERANK_CANDIDATES)
    fts_query = semantic_query = None
    if q and nq:
        fts_query, semantic_query = q, nq
    elif mode == "fts":
        fts_query = q
    elif mode == "semantic":
        semantic_query = q
    else:
        fts_query = semantic_query = q

    fts_results: list[dict] = []
    semantic_payload: dict = {"results": [], "threshold": None, "model": None, "candidate_count": 0}
    if fts_query is not None and _searchable(fts_query):
        fts_results = await search_fts(
            db, fts_query, language, podcast_ids, episode_ids, media_type, pool, ready_only=ready_only
        )
    if semantic_query is not None and _searchable(semantic_query):
        semantic_payload = await search_semantic(
            db, semantic_query, podcast_ids, episode_ids, media_type, pool, ready_only=ready_only
        )

    fused = rrf_fuse(fts_results, semantic_payload.get("results", []))
    fused, reranked = await _maybe_rerank(db, nq or q, fused, rerank_source)
    results = fused[:limit]
    return {
        "results": results,
        "reranked": reranked,
        "total": len(results),
        "threshold": semantic_payload.get("threshold"),
        "model": semantic_payload.get("model"),
        "candidate_count": semantic_payload.get("candidate_count", 0),
    }
