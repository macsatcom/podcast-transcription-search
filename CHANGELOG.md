# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Backup and restore** — Settings → Backup downloads the whole database as one
  file (pg_dump custom format) and restores it from an uploaded file (type
  RESTORE). The file is validated first, a backup from a newer app is refused,
  and the restore is one transaction: on failure nothing changes. Older backups
  are upgraded to the current schema after restoring.
- **Reset failed episodes** — the Queue page has Reset per failed episode and
  Reset all failed; they go back to new and are held until processed manually.
- **Repair tools** — `POST /api/episodes/reset-batch` (reset many, held) and
  `POST /api/episodes/relabel-languages` (fix language labels from the text and
  re-summarize the changed ones).
- **Remove from the queue** — remove one, selected or all queued episodes; removed episodes are held and not re-queued automatically until you process them manually (shown with a "held" badge).
- **Processing concurrency setting** — choose in the admin how many episodes
  are processed at the same time (1–8); changes apply live, without a restart.
- **Sync now and sync health** — one sync service for RSS and Audiobookshelf,
  with Sync now buttons, sync status, error backoff and a health panel.
- **Reliable processing queue** — the queue recovers after a restart, never
  starts a second paid run for the same episode, and retries transient
  failures a bounded number of times (the retry state shows in the admin).
- **Costs and budget cap** — a cost dashboard with a monthly budget cap. Cost
  is recorded per stage (transcribe, summarize, embed) in a ledger.
- **Notifications** — webhook/ntfy alerts for failures and saved-search matches.
- **Transcript export, timestamp deep links, and manual processing** —
  transcripts can be exported, search hits link to the exact timestamp, and a
  manually processed episode jumps the queue.
- **Better search** — hybrid search fuses keyword and semantic results with
  Reciprocal Rank Fusion. Optional LLM reranking is available for the admin
  and, opt-in, for portals. Chunks are embedded with episode context.
- **Embedding model cutover** — changing the embedding model or dimensions
  re-embeds newest first, with a cost estimate, pause/resume and a Finish
  cutover action. Search reads the old and new vectors until the switch is done.
- **Saved searches with alerts** — a notification is sent when new episodes match.
- **Search evaluation** — `scripts/eval_search.py` reports recall@k and MRR.
  Reranking is off unless `--rerank` is passed.

### Changed

- **Admin split into Settings and Status** — Settings holds configuration
  (OpenRouter split into Models, Search and Processing); the new Status page
  (`/admin/status`) shows costs and budget, re-embed progress, sources, health and data
  quality.
- **Search ordering** — in auto mode, results are ranked by RRF instead of
  raw scores. Reranking is skipped once the monthly budget is reached.
- **Keyword search syntax** — queries use web-search syntax: `"exact phrase"`,
  `or`, and `-word` to exclude.
- **Embedding dimensions** — new non-legacy embedding models default to
  2048 dimensions. Existing 3072-dim data keeps working.
- **Quieter logs** — httpx/httpcore INFO request logs are silenced because
  URLs can carry secrets.
- **Cost accounting** — monthly spend and the cap come from the per-stage
  ledger, so failed runs still count.
- **Faster topics and lower memory use** — clustering runs per episode with
  PCA, and audio streams to disk.

### Fixed

- **Whisper repetition loops** — self-hosted whisper.cpp is called with
  `max_context=0` and `suppress_nst`, never translates, and the language is
  detected on clips from inside the episode (25/50/75 %) instead of the first
  30 seconds where inserted ads often are another language; when the clips
  disagree whisper decides per file. A transcript with repetition loops is
  rejected instead of saved. The language label comes from common words in the
  whole text, not from counting æ/ø/å.
- **Re-embed survives rate limits** — embedding requests retry 429 and
  transient 5xx/network errors with backoff (honouring `Retry-After`) instead of
  stopping the whole run on the first refusal.
- **Postgres image updates** — a collation version mismatch after a `pgvector`
  image update is repaired automatically at startup (text indexes rebuilt,
  version recorded); no manual database commands needed.
- **Embedding model switch** — re-embedding to a model with another vector size
  (e.g. 3072 → 2048) no longer fails on the first batch, and a failed re-embed
  now shows its error in the admin.
- **Embedding model list** — the admin model picker now lists all OpenRouter
  embedding models (fetched from `/embeddings/models`), not only
  `text-embedding-3-large`.
- **Audio temp dir permissions** — when the `/tmp/audio` mount is not writable
  by the app user, downloads fall back to a private temp dir instead of failing.

### Embedding model bake-off (2026-12-25)

Recommended production model: **`google/gemini-embedding-2` at 2048
dimensions**, no query prefix. Keep `semantic_distance_threshold` as is until it
has been recalibrated on real queries.

Method: 50 ready episodes from all 7 transcribed podcasts (36 Danish, 14
English; 3,494 chunks embedded with the `ctx1` context header). 198 queries
(half keyword, half conceptual) generated by `openai/gpt-6-luna` from random
mid-episode passages; the source episode is the relevant result. Episodes are
ranked by their best chunk (cosine). Embedding only — no keyword fusion or
reranking.

| Model | Dims | R@1 | R@5 | MRR | MRR DA | MRR EN | Full re-embed (est.) |
|---|---|---|---|---|---|---|---|
| google/gemini-embedding-2 | 2048 | 0.79 | 0.95 | 0.863 | 0.859 | 0.872 | ~$14 |
| mongodb/voyage-4-large | 2048 | 0.72 | 0.94 | 0.816 | 0.795 | 0.868 | ~$9 |
| mongodb/voyage-4 | 2048 | 0.70 | 0.96 | 0.813 | 0.804 | 0.834 | ~$4.50 |
| qwen/qwen3-embedding-8b (Qwen prefix) | 2048 | 0.68 | 0.96 | 0.805 | 0.793 | 0.835 | ~$0.75 |
| openai/text-embedding-3-large (baseline) | 3072 | 0.66 | 0.94 | 0.777 | 0.744 | 0.861 | ~$10 |
| cohere/embed-5-pro | 2048 | 0.63 | 0.91 | 0.752 | 0.719 | 0.836 | ~$8 |

Paired bootstrap (95% CI) of the MRR gain of Gemini: +0.086 [+0.044, +0.128]
over the baseline and +0.046 [+0.005, +0.088] over voyage-4-large. The gain is
mostly in Danish. `nvidia/nemotron-3.5-embed-*` could not be evaluated (8b
endpoint down; 1b gave implausible results).

### Security

- **Expiring, password-bound sessions** — login cookies now expire after 30 days,
  are invalidated by a password change, and are marked `Secure` over HTTPS.
  The token format changed, so existing users are logged out once.
- **Portal rate limits and login throttling** — portal search (60/min) and RAG
  (10/min) are rate limited per IP, and 5 failed portal logins in 15 minutes
  lock out that IP for 15 minutes. With
  `TRUST_PROXY_HEADERS=true`, the client IP comes from the right-most
  `X-Forwarded-For` entry and portals start with uvicorn `--proxy-headers`.
- **Portals restart on auth or scope change** — editing a running portal's
  login settings or podcasts restarts it so the change applies immediately.
- **Hardened content handling** — transcript text is escaped before
  highlighting, portals expose only public fields of ready episodes, and RSS
  fetches are protected against SSRF.

### Deploy checklist

1. Before migration 0008, run `SELECT DISTINCT status FROM episodes;`.
   0008 adds a status constraint and aborts on unknown values.
2. Check `SELECT extversion FROM pg_extension WHERE extname = 'vector';`.
   `halfvec` indexes need pgvector 0.7 or later.
3. Run migration 0012 in a maintenance window, because it rewrites
   `transcript_chunks`.
4. Behind a reverse proxy, set `TRUST_PROXY_HEADERS=true` and make sure the
   portal ports are reachable only through the proxy.
5. After deploying, time one topic refresh.
6. Check these by hand: a seeded `<b>x</b><script>` transcript renders as
   inert text, Sync now works, timestamp deep links work, and the budget-cap
   message appears.

## [0.19.3] - 2026-06-16

### Added

- **Optional authentication for main app and portals** — login/logout UI and
  admin-managed credentials were added for the main app and per-portal access,
  disabled by default to preserve existing open deployments.
- **Portal Episodes tab** — portal home now includes an Episodes tab with
  paginated browsing and compact/tight list rendering tuned for fast scanning.
- **Episodes API podcast filter** — `GET /api/episodes` now supports
  `podcast_ids` for scoped episode retrieval in portal and admin views.

### Changed

- **Clustering execution model** — topic refresh now runs off the event loop via
  `asyncio.to_thread`, keeping the web server responsive during clustering.
- **Topic refresh trigger behavior** — manual `Generate topics` refresh became
  fire-and-forget and now returns explicit `started` / `already_running`
  statuses.

### Fixed

- **Pathological HDBSCAN runtime on high-dimensional embeddings** — clustering
  now forces `algorithm="brute"`, eliminating the severe slowdown observed with
  default auto tree selection on 3072-d vectors.
- **Concurrent clustering overlap** — added a process-level lock so scheduled
  and manual runs do not execute simultaneously.

## [0.19.2] - 2026-06-13

### Added

- **Podcast detail progressive loading controls** — large podcast episode lists
  now load in background pages with explicit **Stop loading older episodes**
  and **Resume loading older episodes** controls so the UI remains responsive
  even for very large feeds.
- **Episode list API pagination offset support** — `GET /api/episodes` now
  supports `offset` in addition to `limit`, enabling incremental loading from
  the UI.
- **Episodes query performance index** — new migration adds
  `ix_episodes_podcast_published` on `(podcast_id, published_at DESC NULLS
  LAST)` to speed podcast-scoped ordered retrieval.

### Changed

- **Safer list API limits** — `GET /api/episodes` now enforces bounded query
  parameters (`limit` default 200, max 500; `offset` min 0) to prevent
  accidental unbounded responses.

### Fixed

- **Large podcast detail pages freezing** — replaced single giant episode fetch
  with paged background loading and debounced filtering, reducing initial render
  cost and keeping filtering usable for large archives.

## [0.19.0] - 2026-05-30

### Added

- **Unified Search & Insights tabbed view** — Search and Insights are now a
  single page (`/search`) with `#search` / `#insights` hash-controlled tabs.
  The `/insights` route redirects to `/search#insights`. The navigation link
  is updated to "Search & Insights".
- **Portal unified tabbed home page** — `portal_search.html` and
  `portal_insights.html` merged into a single `portal_home.html` with the same
  tab model. The portal `/insights` route now redirects to `/#insights`.
- **Chunk-level transcript viewer on portal episode pages** — episode pages
  load `/api/episodes/{id}/chunks` and render each chunk with its timestamp.
  Clicking a timestamp row appends `?t=<seconds>` and highlights + scrolls to
  the nearest chunk. Falls back to the `full_text` blob for episodes
  transcribed before 0.18.0 (where `start_time`/`end_time` are NULL).
- **`GET /api/episodes/{id}/chunks` endpoint** — returns
  `[{chunk_index, text, start_time, end_time}]` ordered by `chunk_index`.
- **"Ask about this" button on search results** — switches to the Insights tab
  and pre-fills the RAG question input with the episode title, enabling
  one-click deep-dive from a search result.

### Removed

- `app/templates/insights.html` — superseded by the tabbed `search.html`.
- `app/templates/portal_search.html` — superseded by `portal_home.html`.
- `app/templates/portal_insights.html` — superseded by `portal_home.html`.

## [0.18.3] - 2026-05-30

### Fixed

- **Semantic search returned no results** — the default cosine-distance
  threshold was 0.40, calibrated against chunk-to-chunk distances. Real
  query-to-document distances with `text-embedding-3-large` are typically
  0.45–0.65 for relevant content; nearly every genuine result was filtered
  out before it could reach the UI. Default raised to 0.65. The threshold
  remains configurable via `semantic_distance_threshold` in the `settings`
  table without a code change.

## [0.18.2] - 2026-05-30

### Fixed

- **Podcast filter dropdowns show only podcasts with transcribed content** —
  the search and insights podcast filters previously listed all podcasts
  regardless of whether any episodes had been transcribed. Both dropdowns now
  filter on `ready_count > 0` so only podcasts with at least one ready episode
  appear as options.

## [0.18.1] - 2026-05-30

### Fixed

- **Migration crash on startup** — replaced `ivfflat` with `hnsw` for the
  3072-dim embedding index. `ivfflat` has a hard 2000-dimension ceiling;
  `text-embedding-3-large` produces 3072-dim vectors, causing Alembic to crash
  at startup and preventing the app from accepting connections. The index
  creation is now wrapped in a `DO/EXCEPTION` block so older pgvector builds
  degrade gracefully to a sequential scan rather than failing hard. No data
  loss — the failed DDL transaction rolled back cleanly.

## [0.18.0] — 2026-05-30

### Search & Insights repair release

The 0.17.x search/insights stack had several architectural issues that produced
poor relevance, poor diversity, and silent failures. This release rebuilds the
retrieval and clustering layers and fixes a handful of P1 bugs.

### Added
- **Re-embedding worker** (`app/services/reembed.py`) — idempotent, resumable
  background task that re-embeds all transcripts when the embedding model
  changes. Status, estimate, trigger, and cancel endpoints under
  `/api/settings/reembed/*`. Admin UI exposes confirm modal and progress.
- **Semantic distance threshold** as a Setting (`semantic_distance_threshold`,
  default `0.40`, sweet spot `0.35`–`0.45`) with admin UI slider. Applied
  consistently across search, RAG, and clustering.
- **Alembic** baseline + delta migration. `alembic upgrade head` runs on
  application startup via the FastAPI lifespan handler.
- **Per-chunk evidence chips** with `?t=<seconds>` deep-links in the Insights
  page (topic clusters and RAG sources both surface direct timestamps).
- **MMR re-ranking** (λ=0.7) for RAG with a per-episode cap of 2, so one
  verbose episode can no longer dominate the answer context.
- **Low-confidence fallback** for RAG: when fewer than 4 chunks pass the
  distance threshold, surface the snippets directly instead of asking the LLM
  to fabricate an answer.
- **LLM-generated topic labels** via `gpt-4o-mini` with representative
  excerpts stored in `TopicCluster.representative_chunks` (JSONB).

### Changed
- **Default embedding model** is now `openai/text-embedding-3-large`
  (3072-dim, multilingual). Switching models in Settings auto-queues a full
  re-embed of every transcript.
- **Chunking** rewritten to 250-token / 40-token-overlap segment-aligned
  windows with explicit `start_time` / `end_time` metadata per chunk.
  `embed_chunks` now returns `(model, embeddings)`.
- **Semantic search** rewritten (`app/services/searcher.py`) to a
  candidate-pool + episode-aggregation pattern: top-200 chunks below threshold,
  filtered by current embedding model, aggregated to one row per episode with
  up to 3 supporting evidence chunks at ≥0.03 diversity floor.
- **Topic clustering** (`app/services/clustering.py`) rewritten to chunk-level
  HDBSCAN on normalized embeddings with euclidean distance,
  `min_cluster_size = max(3, sqrt(N)/4)`, model-filtered, with top-5
  centroid-closest representatives stored as JSONB. Prior auto-generated
  clusters are wiped before each run; manual clusters are preserved.
- **RAG citation format** is now `[Podcast — Episode title, MM:SS]` and the
  LLM is required to include the citation tag inline after each claim.
- **Sources payload** for RAG is per-chunk (snippet + start_time + citation),
  not per-episode, so the UI can render one chip per piece of evidence.
- **Pipeline** persists chunk metadata produced by the embedder rather than
  recomputing it later. Stage timeouts are now defined in `STAGE_TIMEOUTS`.
- **Insights `/topics` API** correctly filters by `podcast_id` via an inner
  join on `EpisodeTopic`+`Episode` instead of returning the global cluster set.

### Fixed (P1 audit)
- **SQL injection** closure in the search code path.
- **ABS adapter** lifecycle: now exposes `async with` context-manager semantics
  so HTTP clients are no longer leaked.
- **Pipeline stage snapshot** is captured before mutation so retries see a
  consistent view of stage state.
- **Whisper** discovery and timeout handling: explicit per-stage timeouts and
  graceful failure when the model binary cannot be located.
- Removed dead code paths and unused helpers exposed by the audit.

### Schema
- New columns on `transcript_chunks`: `embedding_model`, `embedding_dim`,
  `start_time`, `end_time`.
- `TopicCluster.embedding` widened to `Vector(3072)`; new
  `representative_chunks` (JSONB) and `source` (`auto` / `manual`) columns.
- Partial ivfflat index on `transcript_chunks.embedding` filtered to
  `embedding_dim = 3072`; expression GIN index on
  `to_tsvector('simple', full_text)`.

### Migration notes
- On first start of 0.18.0, Alembic stamps the baseline and applies the delta.
- The default embedding model changed; the re-embed worker auto-runs once on
  the first model switch. Monitor progress under Settings → Re-embedding.
- The default `semantic_distance_threshold` is `0.40`. If your previous
  deployment relied on a looser de-facto threshold, raise it temporarily under
  Settings until the new corpus has finished re-embedding.
