"""Search engine: keyword (FTS) and semantic (pgvector cosine).

Semantic search:
- Filters by `embedding_model` and `embedding_dim` so query/doc vectors are
  always in the same space (no cross-model drift or dimension mismatch while
  a re-embed is half done).
- During a model cutover (see app.services.cutover) it also queries the
  previous (model, dim) and merges both episode lists by rank.
- Filters by configurable cosine-distance threshold (default 0.40) so
  irrelevant chunks below the relevance bar never appear.
- Aggregates chunk hits at the episode level: each result represents one
  episode with up to 3 evidence chunks (best chunk + up to 2 supporting
  chunks with non-trivial diversity from the best).
- Episode aggregation provides cross-episode diversity; we deliberately
  skip explicit MMR over the chunk candidate set and revisit only if
  near-duplicate chunks within a single episode become a quality issue.
"""

import html
import logging

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from app.services import cutover
from app.services.embedder import get_embedding_config
from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.setting_keys import (
    DEFAULT_DISTANCE_THRESHOLD,
    DEFAULT_EMBEDDING_MODEL,  # noqa: F401  (re-exported for existing importers)
    SEMANTIC_DISTANCE_THRESHOLD,
    SUPPORTED_EMBEDDING_DIMENSIONS,
)
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)

# Diversity floor: a supporting chunk in the same episode must be at least
# this much further from the query than the episode's best chunk to be kept.
# Cheap proxy for MMR within the episode-grouping step.
SUPPORTING_CHUNK_DIVERSITY = 0.03

# Embedding dimensions with a partial halfvec HNSW index (see migrations 0005, 0012).
SUPPORTED_DIMS = frozenset(SUPPORTED_EMBEDDING_DIMENSIONS)

# Max chunks shown per episode in the results payload.
MAX_CHUNKS_PER_EPISODE = 3

# Top-K candidate chunks pulled from Postgres before episode aggregation.
SEMANTIC_CANDIDATE_POOL = 200

# Whitelist of Postgres text-search configurations we accept. Anything outside
# this set is coerced to 'simple' so the regconfig name is never user-controlled.
_FTS_LANG_WHITELIST = frozenset(
    {
        "simple",
        "danish",
        "english",
        "german",
        "swedish",
        "norwegian",
        "french",
        "spanish",
        "italian",
        "dutch",
        "portuguese",
        "finnish",
        "russian",
    }
)


def safe_headline(raw: str) -> str:
    """Escape a ts_headline result whose marks are \\u0002/\\u0003, then restore <mark> tags."""
    return html.escape(raw or "").replace("\u0002", "<mark>").replace("\u0003", "</mark>")


def _safe_lang(language: str) -> str:
    return language if language in _FTS_LANG_WHITELIST else "simple"


# pgvector's hnsw.ef_search upper bound.
HNSW_EF_SEARCH_MAX = 1000

_scan_settings_warned = False


async def _set_local(session: AsyncSession, name: str, value: str) -> bool:
    """Transaction-local set_config in a savepoint, so an unknown parameter can't abort the search."""
    try:
        async with session.begin_nested():
            await session.execute(text("SELECT set_config(:name, :value, true)"), {"name": name, "value": value})
        return True
    except DBAPIError:
        return False


async def enable_iterative_hnsw_scan(session: AsyncSession, candidate_pool: int) -> None:
    """Let the partial HNSW index return more than the default 40 candidates.

    Filters (model, podcast scope, threshold) run after the approximate scan,
    which otherwise stops at ef_search rows. iterative_scan (pgvector >= 0.8)
    keeps scanning; a larger ef_search is the version-independent fallback.
    """
    global _scan_settings_warned
    ef_search = str(min(max(candidate_pool, 40), HNSW_EF_SEARCH_MAX))
    ok = await _set_local(session, "hnsw.iterative_scan", "strict_order")
    ok = await _set_local(session, "hnsw.ef_search", ef_search) and ok
    if not ok and not _scan_settings_warned:
        _scan_settings_warned = True
        logger.warning("Could not apply HNSW scan settings; semantic results may be truncated (pgvector < 0.8?)")


def _vector_literal(values: list[float]) -> str:
    # pgvector accepts text input of the form '[v1,v2,...]' which we cast with
    # ::vector inside the SQL. Bound as a normal text parameter — never
    # interpolated into the SQL string.
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


async def _get_distance_threshold(session: AsyncSession) -> float:
    return await SettingsService(session).get_float(SEMANTIC_DISTANCE_THRESHOLD, DEFAULT_DISTANCE_THRESHOLD)


async def search_fts(
    session: AsyncSession,
    query: str,
    language: str = "danish",
    podcast_ids: list[str] | None = None,
    episode_ids: list[str] | None = None,
    media_type: str | None = None,
    limit: int = 20,
    ready_only: bool = False,
) -> list[dict]:
    lang = _safe_lang(language)

    # Use the stored generated tsvector column (ts_danish / ts_english / etc.)
    # when it exists, so ts_rank reads a precomputed value instead of
    # recomputing to_tsvector from the full full_text on every matched row.
    # Columns exist for danish and english; fall back to the expression form
    # for any other whitelisted language.
    _stored_ts_col = {
        "danish": "ft.ts_danish",
        "english": "ft.ts_english",
    }
    ts_col = _stored_ts_col.get(lang, f"to_tsvector('{lang}', ft.full_text)")
    tsq = f"websearch_to_tsquery('{lang}', :query)"

    conditions = [f"{ts_col} @@ {tsq}"]
    params: dict = {"query": query, "limit": limit}

    if podcast_ids:
        conditions.append("e.podcast_id = ANY(:podcast_ids)")
        params["podcast_ids"] = podcast_ids
    if episode_ids:
        conditions.append("e.id = ANY(:episode_ids)")
        params["episode_ids"] = episode_ids
    if media_type:
        conditions.append("e.media_type = :media_type")
        params["media_type"] = media_type

    conditions.append("e.media_type != 'ebook'")
    if ready_only:
        conditions.append("e.status = 'ready'")

    where_clause = " AND ".join(conditions)

    sql = text(f"""
        SELECT e.id AS episode_id, e.title AS episode_title, e.published_at,
               p.title AS podcast_title, p.cover_url, e.media_type,
               ts_headline('{lang}', translate(ft.full_text, E'\\x02\\x03', ''),
                           {tsq},
                           'StartSel=\u0002, StopSel=\u0003, MaxWords=60, MinWords=20') AS snippet
        FROM transcripts ft
        JOIN episodes e ON e.id = ft.episode_id
        JOIN podcasts p ON p.id = e.podcast_id
        WHERE {where_clause}
        ORDER BY ts_rank({ts_col}, {tsq}) DESC
        LIMIT :limit
    """)

    result = await session.execute(sql, params)
    rows = result.fetchall()
    return [
        {
            "episode_id": str(r.episode_id),
            "episode_title": r.episode_title,
            "published_at": r.published_at.isoformat() if r.published_at else None,
            "podcast_title": r.podcast_title,
            "cover_url": r.cover_url,
            "media_type": r.media_type,
            "snippet": safe_headline(r.snippet),
            "type": "fts",
        }
        for r in rows
    ]


async def search_semantic(
    session: AsyncSession,
    query: str,
    podcast_ids: list[str] | None = None,
    episode_ids: list[str] | None = None,
    media_type: str | None = None,
    limit: int = 20,
    ready_only: bool = False,
) -> dict:
    """Semantic episode search.

    Returns a dict (not a list) so the caller can surface the threshold and
    model used for the query — useful for empty-state UX ('no results above
    threshold X') and for debugging cross-model drift.

    Shape::

        {
            "results": [
                {
                    "episode_id": "...",
                    "episode_title": "...",
                    ...,
                    "score": 0.78,                   # 1 - best_distance
                    "snippet": "best chunk text",    # legacy/back-compat
                    "chunk_index": 12,                # legacy/back-compat
                    "chunks": [
                        {"text": "...", "chunk_index": 12,
                         "distance": 0.22, "score": 0.78,
                         "start_time": 145.3, "end_time": 192.7},
                        ...
                    ],
                    "type": "semantic",
                },
                ...
            ],
            "threshold": 0.40,
            "model": "openai/text-embedding-3-large",
            "candidate_count": 187,
        }
    """
    threshold = await _get_distance_threshold(session)
    config = await get_embedding_config(session)
    model = config.model
    dim = config.dimensions
    empty = {"results": [], "threshold": threshold, "model": model, "candidate_count": 0}
    if dim not in SUPPORTED_DIMS:
        logger.warning("Semantic search skipped: unsupported embedding dimension %d", dim)
        return empty
    configs = [config]
    # May clear the previous config once its chunks are gone (idempotent settings write).
    previous = await cutover.dual_read_config(session, config)
    if previous is not None and previous.dimensions in SUPPORTED_DIMS:
        configs.append(previous)
    api_key = await get_api_key(session)

    # Query-time embeddings aren't tied to an episode, so no cost_events row.
    async with OpenRouterClient(api_key=api_key) as client:
        embeddings = await cutover.embed_queries(client, configs, query)
    configs = configs[: len(embeddings)]

    ranked: list[list[dict]] = []
    candidate_count = 0
    for c, query_embedding in zip(configs, embeddings, strict=True):
        if len(query_embedding) != c.dimensions:
            logger.warning(
                "Semantic search skipped %s: query embedding has %d dims, expected %d",
                c.model,
                len(query_embedding),
                c.dimensions,
            )
            continue
        episodes, rows = await _semantic_episodes(
            session, query_embedding, c.model, c.dimensions, threshold, podcast_ids, episode_ids, media_type, ready_only
        )
        ranked.append(episodes)
        candidate_count += rows

    # During a cutover each list is ranked by its own model's distance; merge by rank only.
    aggregated = ranked[0] if len(ranked) == 1 else cutover.merge_by_rank(ranked, "episode_id")
    aggregated = aggregated[:limit]

    results: list[dict] = []
    for agg in aggregated:
        best = agg["chunks"][0]
        results.append(
            {
                "episode_id": agg["episode_id"],
                "episode_title": agg["episode_title"],
                "published_at": agg["published_at"],
                "podcast_title": agg["podcast_title"],
                "cover_url": agg["cover_url"],
                "media_type": agg["media_type"],
                "snippet": best["text"],
                "score": best["score"],
                "chunk_index": best["chunk_index"],
                "chunks": agg["chunks"],
                "type": "semantic",
            }
        )

    return {
        "results": results,
        "threshold": threshold,
        "model": model,
        "candidate_count": candidate_count,
    }


async def _semantic_episodes(
    session: AsyncSession,
    query_embedding: list[float],
    model: str,
    dim: int,
    threshold: float,
    podcast_ids: list[str] | None,
    episode_ids: list[str] | None,
    media_type: str | None,
    ready_only: bool,
) -> tuple[list[dict], int]:
    """Episodes ranked by best chunk distance among chunks of exactly (model, dim), plus the row count."""
    qvec = _vector_literal(query_embedding)

    # `dim` is a validated SUPPORTED_DIMS member, never user input. It is inlined
    # (not bound) so the planner can match the partial HNSW index for that dim,
    # and the dim filter comes first so the cast never sees a row of another size.
    conditions = [
        f"chunk.embedding_dim = {dim}",
        "chunk.embedding_model = :model",
        f"chunk.embedding::halfvec({dim}) <=> (:qvec)::halfvec({dim}) <= :threshold",
    ]
    params: dict = {
        "qvec": qvec,
        "threshold": threshold,
        "model": model,
        "candidate_pool": SEMANTIC_CANDIDATE_POOL,
    }
    if podcast_ids:
        conditions.append("e.podcast_id = ANY(:podcast_ids)")
        params["podcast_ids"] = podcast_ids
    if episode_ids:
        conditions.append("e.id = ANY(:episode_ids)")
        params["episode_ids"] = episode_ids
    if media_type:
        conditions.append("e.media_type = :media_type")
        params["media_type"] = media_type

    conditions.append("e.media_type != 'ebook'")
    if ready_only:
        conditions.append("e.status = 'ready'")

    where_clause = " AND ".join(conditions)

    sql = text(f"""
        SELECT chunk.text, chunk.chunk_index, chunk.start_time, chunk.end_time,
               chunk.embedding::halfvec({dim}) <=> (:qvec)::halfvec({dim}) AS distance,
               e.id AS episode_id, e.title AS episode_title, e.published_at,
               p.title AS podcast_title, p.cover_url, e.media_type
        FROM transcript_chunks chunk
        JOIN transcripts t ON t.id = chunk.transcript_id
        JOIN episodes e ON e.id = t.episode_id
        JOIN podcasts p ON p.id = e.podcast_id
        WHERE {where_clause}
        ORDER BY distance ASC
        LIMIT :candidate_pool
    """)

    await enable_iterative_hnsw_scan(session, SEMANTIC_CANDIDATE_POOL)
    result = await session.execute(sql, params)
    rows = result.fetchall()

    # Episode aggregation: best chunk + up to MAX_CHUNKS_PER_EPISODE-1
    # supporting chunks with diversity floor.
    by_episode: dict[str, dict] = {}
    for r in rows:
        eid = str(r.episode_id)
        chunk_payload = {
            "text": r.text,
            "chunk_index": r.chunk_index,
            "distance": float(r.distance),
            "score": float(1.0 - r.distance),
            "start_time": float(r.start_time) if r.start_time is not None else None,
            "end_time": float(r.end_time) if r.end_time is not None else None,
        }
        agg = by_episode.get(eid)
        if agg is None:
            by_episode[eid] = {
                "episode_id": eid,
                "episode_title": r.episode_title,
                "published_at": r.published_at.isoformat() if r.published_at else None,
                "podcast_title": r.podcast_title,
                "cover_url": r.cover_url,
                "media_type": r.media_type,
                "best_distance": chunk_payload["distance"],
                "chunks": [chunk_payload],
            }
            continue

        if len(agg["chunks"]) >= MAX_CHUNKS_PER_EPISODE:
            continue

        if chunk_payload["distance"] - agg["best_distance"] >= SUPPORTING_CHUNK_DIVERSITY:
            agg["chunks"].append(chunk_payload)

    return sorted(by_episode.values(), key=lambda e: e["best_distance"]), len(rows)
