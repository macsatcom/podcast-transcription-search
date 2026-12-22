"""Hybrid search: FTS + semantic fused with Reciprocal Rank Fusion.

Query-time embeddings are not tied to an episode, so no cost ledger rows are written here.
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.services.searcher import search_fts, search_semantic

RRF_K = 60
RERANK_CANDIDATES = 30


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
    return {"results": [], "total": 0, "threshold": None, "model": None, "candidate_count": 0}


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
) -> dict:
    """podcast_ids=None means all podcasts; [] means no results."""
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
        fts_results = await search_fts(db, fts_query, language, podcast_ids, episode_ids, media_type, pool, ready_only=ready_only)
    if semantic_query is not None and _searchable(semantic_query):
        semantic_payload = await search_semantic(db, semantic_query, podcast_ids, episode_ids, media_type, pool, ready_only=ready_only)

    results = rrf_fuse(fts_results, semantic_payload.get("results", []))[:limit]
    return {
        "results": results,
        "total": len(results),
        "threshold": semantic_payload.get("threshold"),
        "model": semantic_payload.get("model"),
        "candidate_count": semantic_payload.get("candidate_count", 0),
    }
