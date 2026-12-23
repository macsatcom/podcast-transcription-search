# Search Quality Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make search results measurably more accurate, staying 100% on OpenRouter, by adding an evaluation harness, better keyword matching, hybrid rank fusion, LLM reranking, contextual chunk embeddings, and support for newer embedding models at configurable dimensions.

**Architecture:** A new `app/services/hybrid.py` becomes the single search entry point (used by the API router and the eval script): it runs FTS and semantic search, fuses them with Reciprocal Rank Fusion, and optionally reranks the top candidates with an LLM. Embeddings become dimension-agnostic (untyped pgvector column + per-dimension partial HNSW indexes), and each chunk is embedded with a short episode-context header. A recipe string on each chunk lets the existing re-embed worker detect and redo chunks embedded the old way.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy async, PostgreSQL + pgvector (`halfvec`), Alembic, OpenRouter (`/embeddings`, `/chat/completions`), pytest + pytest-asyncio.

**Spec:** No separate spec document; the requirements come from the design conversation of 2026-12-22, summarised here:
1. Stay on OpenRouter for everything.
2. Accuracy matters more than price.
3. Content is mostly Danish, some English.
4. Candidate embedding models to compare: `cohere/embed-5-pro`, `mongodb/voyage-4-large`, `qwen/qwen3-embedding-8b`, with `openai/text-embedding-3-large` as the baseline.
5. Improvements in priority order: eval set → RRF fusion + looser FTS → reranker → contextual chunks + model switch → (optional) chunk-size tuning.

## Global Constraints

- All model calls go through `OpenRouterClient` in `app/services/openrouter.py`; no new providers or SDKs.
- No new runtime dependencies in `pyproject.toml`.
- Every new tunable is a `Setting` row with a module-level default constant, following the `semantic_distance_threshold` pattern in `app/services/searcher.py:75-87`, and is added to the allow-list in `app/routers/api_settings.py:18`.
- pgvector HNSW limits: `vector` ≤ 2000 dims, `halfvec` ≤ 4000 dims. All indexed embeddings use `halfvec(<dim>)` expression indexes.
- Supported embedding dimensions: `3072` (legacy, existing data) and `2048` (new default target). `DEFAULT_EMBEDDING_DIMENSIONS = 2048`.
- RRF constant `k = 60`.
- Rerank candidate pool: `RERANK_CANDIDATES = 30`.
- Context header max summary length: `CONTEXT_SUMMARY_CHARS = 400`.
- The API response shape of `GET /api/search` stays backward compatible: `results[]` items keep `episode_id`, `episode_title`, `snippet`, `score`, `type`, and `chunks` (when semantic evidence exists).
- `ruff check .` and `pytest` must pass after every task.

## Review Focus

1. **Empty or punctuation-only query** (`q="   "`, `q="!!"`): must return `results: []`, not a 500. `websearch_to_tsquery` returns an empty tsquery and the embed call must be skipped. Test in Task 3.
2. **Reranker failure or garbage output** (timeout, non-JSON, missing ids): search must silently fall back to the RRF order and log a warning. Test in Task 4.
3. **Mixed-model corpus during re-embed**: while chunks are half migrated, semantic search must only compare against chunks with the active model *and* dimension, and must never raise a pgvector dimension-mismatch error. Test in Task 6.
4. **Episode with no summary** (summary is `NULL` or empty): the context header must still build, with title lines only. Test in Task 7.
5. **Danish characters and compound words in FTS** (`"æblekage"`, `"-reklame"` exclusion): `websearch_to_tsquery('danish', …)` must match stemmed forms and honour exclusions. Test in Task 2.

---

## File Structure

| File | Responsibility |
|---|---|
| `eval/queries.json` (create) | Hand-written test queries with expected episode ids. Owned by the user. |
| `app/services/eval_metrics.py` (create) | Pure functions: `recall_at_k`, `mrr`. |
| `scripts/eval_search.py` (create) | CLI that runs every eval query through `hybrid_search` and prints the metrics. |
| `app/services/hybrid.py` (create) | `rrf_fuse`, `hybrid_search`: the single search entry point. |
| `app/services/reranker.py` (create) | LLM reranking via OpenRouter chat completions, with fallback. |
| `app/services/searcher.py` (modify) | `websearch_to_tsquery`, dimension-aware semantic SQL, query prefix. |
| `app/routers/api_search.py` (modify) | Delegates to `hybrid_search`. |
| `app/services/openrouter.py` (modify) | `embed_batch` with `dimensions`. |
| `app/services/embedder.py` (modify) | `build_context_header`, contextual + batched `embed_chunks`. |
| `app/services/reembed.py` (modify) | Recipe-aware idempotency, contextual + batched embedding. |
| `app/models/transcript.py`, `app/models/topic.py` (modify) | Untyped `Vector()` column, `embedding_recipe` column. |
| `alembic/versions/0007_flexible_embedding_dims.py` (create) | Schema change + 2048-dim partial HNSW index. |
| `app/templates/search.html`, `app/templates/portal_home.html` (modify) | Badge for `type == "hybrid"`. |

---

### Task 1: Evaluation harness

**Files:**
- Create: `app/services/eval_metrics.py`
- Create: `eval/queries.json`
- Create: `scripts/eval_search.py`
- Test: `tests/test_eval_metrics.py`

**Interfaces:**
- Produces: `recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float`, `mrr(ranked_ids: list[str], relevant_ids: set[str]) -> float`.
- Produces: `eval/queries.json` format: `[{"query": str, "mode": "fts"|"semantic"|"auto", "language": "danish"|"english", "relevant_episode_ids": [str, ...]}]`.
- Consumes (from Task 3 onward; until then it calls the existing router logic): `hybrid_search(...)`.

- [ ] **Step 1: Write the failing tests**

```python
from app.services.eval_metrics import mrr, recall_at_k


def test_recall_at_k_counts_hits_in_top_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z"}, k=2) == 1 / 3
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0


def test_recall_empty_relevant_is_zero():
    assert recall_at_k(["a"], set(), k=5) == 0.0


def test_mrr_uses_first_relevant_rank():
    assert mrr(["x", "y", "a"], {"a"}) == 1 / 3
    assert mrr(["x"], {"a"}) == 0.0
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `pytest tests/test_eval_metrics.py -v`. Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement both functions in `app/services/eval_metrics.py`**

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `pytest tests/test_eval_metrics.py -v`. Expected: 3 passed.

- [ ] **Step 5: Create `scripts/eval_search.py`**

Usage: `python scripts/eval_search.py [--file eval/queries.json] [--k 10] [--label NAME]`. It opens an `async_session()`, runs each query, and takes the episode ids from `results` in order. Output per query: query, recall@k, reciprocal rank. Summary: mean recall@10, mean MRR, and the label. It also appends one JSON line to `eval/results.jsonl` with `{label, timestamp, model, dims, recall, mrr}`, so runs can be compared over time.

- [ ] **Step 6: Create `eval/queries.json` with 3 placeholder entries and a `_comment` field**

The comment tells the user to replace them with 20–30 real queries: about two-thirds Danish, a mix of exact-phrase, vague, and conceptual searches.

- [ ] **Step 7: Record the baseline**

Run: `python scripts/eval_search.py --label baseline` against the dev database, once the user has filled in the queries. Expected: prints the metrics and writes the first line to `eval/results.jsonl`.

- [ ] **Step 8: Commit**

```bash
git add app/services/eval_metrics.py scripts/eval_search.py eval/queries.json tests/test_eval_metrics.py
git commit -m "feat: add search evaluation harness (recall@k, MRR)"
```

---

### Task 2: Looser keyword matching with `websearch_to_tsquery`

**Files:**
- Modify: `app/services/searcher.py:116` (the `tsq` expression)
- Test: `tests/integration/test_search_api.py`

**Interfaces:**
- Produces: `search_fts` keeps its signature; matching semantics become web-search style (AND between words, `"quoted phrase"`, `-exclude`, `or`).

- [ ] **Step 1: Write the failing integration tests**

```python
async def test_fts_matches_words_in_any_order(client, db_session):
    await _seed_ready_episode(db_session, text_body="Vi talte om funding til vores startup i går.")
    await db_session.commit()
    r = await client.get("/api/search", params={"q": "startup funding", "mode": "fts"})
    assert len(r.json()["results"]) == 1


async def test_fts_honours_exclusion(client, db_session):
    await _seed_ready_episode(db_session, text_body="Opskrift på æblekage med reklame.")
    await db_session.commit()
    r = await client.get("/api/search", params={"q": "æblekage -reklame", "mode": "fts"})
    assert r.json()["results"] == []
```

- [ ] **Step 2: Run them and confirm the first one fails**

Run: `pytest tests/integration/test_search_api.py -k "any_order or exclusion" -v`. Expected: `any_order` FAILS, because `phraseto_tsquery` requires adjacency.

- [ ] **Step 3: Replace `phraseto_tsquery` with `websearch_to_tsquery`**

In `app/services/searcher.py:116`, replace `phraseto_tsquery` with `websearch_to_tsquery`. `ts_headline` already reuses `tsq`.

- [ ] **Step 4: Run the full search test file and confirm it passes**

Run: `pytest tests/integration/test_search_api.py -v`. Expected: all pass.

- [ ] **Step 5: Commit** (`feat: use websearch_to_tsquery for keyword search`)

---

### Task 3: Hybrid search with Reciprocal Rank Fusion

**Files:**
- Create: `app/services/hybrid.py`
- Modify: `app/routers/api_search.py:22-58` (replace the body with one call)
- Modify: `app/templates/search.html:81,86`, `app/templates/portal_home.html:244-249`
- Test: `tests/test_hybrid.py`, `tests/integration/test_search_api.py`

**Interfaces:**
- Consumes: `search_fts(...) -> list[dict]`, `search_semantic(...) -> dict` (unchanged).
- Produces:
  - `rrf_fuse(fts: list[dict], semantic: list[dict], k: int = 60) -> list[dict]`. It merges on `episode_id` and scores each item as `Σ 1/(k + rank)` (rank is 1-based within each list). Output items carry `rrf_score: float`. `type` is `"fts"`, `"semantic"`, or `"hybrid"` (found by both). On merge, take `snippet` from FTS (it contains `<mark>`) and `chunks`/`score` from semantic. Sort by `rrf_score` descending.
  - `async hybrid_search(db, *, q: str, nq: str, mode: str, language: str, podcast_ids: list[str] | None, episode_ids: list[str] | None, media_type: str | None, limit: int) -> dict`. It returns the same dict shape the router returns today (`results`, `total`, `threshold`, `model`, `candidate_count`). The routing rules for `q`/`nq`/`mode` are preserved from `api_search.py:28-37`. Each sub-search is called with `limit=max(limit, RERANK_CANDIDATES)`; the fused list is cut to `limit` at the end.

- [ ] **Step 1: Write the failing unit tests**

```python
from app.services.hybrid import rrf_fuse


def _r(eid, t, **kw):
    return {"episode_id": eid, "type": t, "snippet": f"{t}-{eid}", **kw}


def test_item_in_both_lists_ranks_first_and_is_hybrid():
    out = rrf_fuse([_r("a", "fts"), _r("b", "fts")], [_r("c", "semantic"), _r("b", "semantic", chunks=[1], score=0.8)])
    assert [o["episode_id"] for o in out][0] == "b"
    assert out[0]["type"] == "hybrid"
    assert out[0]["snippet"] == "fts-b" and out[0]["chunks"] == [1] and out[0]["score"] == 0.8


def test_rrf_score_formula():
    out = rrf_fuse([_r("a", "fts")], [], k=60)
    assert out[0]["rrf_score"] == 1 / 61


def test_empty_inputs():
    assert rrf_fuse([], []) == []
```

- [ ] **Step 2: Run them and confirm they fail** (`pytest tests/test_hybrid.py -v`, expected: ImportError)

- [ ] **Step 3: Implement `rrf_fuse` and `hybrid_search` in `app/services/hybrid.py`**

Add the module constants `RRF_K = 60` and `RERANK_CANDIDATES = 30`. When `q.strip()` / `nq.strip()` is empty, skip that sub-search (Review Focus #1).

- [ ] **Step 4: Make `api_search.search` a thin wrapper that returns `await hybrid_search(...)`**

- [ ] **Step 5: Add the empty-query integration test**

```python
async def test_blank_query_returns_empty(client):
    for q in ["   ", "!!"]:
        r = await client.get("/api/search", params={"q": q})
        assert r.status_code == 200 and r.json()["results"] == []
```

- [ ] **Step 6: Update the badges in both templates**

`'hybrid'` shows "Keyword + Semantic" (reusing the semantic badge class). Its detail line shows `'Relevance: ' + score`, falling back to `'Match: ' + keyword` when `score` is missing.

- [ ] **Step 7: Run the tests and confirm they pass** (`pytest tests/test_hybrid.py tests/integration/test_search_api.py -v`)

- [ ] **Step 8: Run the eval** (`python scripts/eval_search.py --label rrf`) and note the change from baseline in the commit message.

- [ ] **Step 9: Commit** (`feat: hybrid search with reciprocal rank fusion`)

---

### Task 4: LLM reranker

**Files:**
- Create: `app/services/reranker.py`
- Modify: `app/services/hybrid.py` (call the reranker after fusion)
- Modify: `app/routers/api_settings.py:18` (allow-list `rerank_model`)
- Modify: `app/templates/admin.html` (text input for `rerank_model`, next to the embedding model selector)
- Test: `tests/test_reranker.py`

**Interfaces:**
- Consumes: `OpenRouterClient._post("chat/completions", payload)`, and fused results from Task 3.
- Produces: `async rerank(client: OpenRouterClient, model: str, query: str, items: list[dict]) -> list[dict]`. It returns `items` reordered and adds `rerank_score: float` (0–10). On any exception, invalid JSON, or missing ids, it returns `items` unchanged and logs a warning.
- Setting `rerank_model`: default `""` means disabled. Suggested value to document in the admin hint: `google/gemini-2.5-flash`. This needs a fast model with strong Danish; the implementer must confirm the id exists via `GET https://openrouter.ai/api/v1/models` before writing the hint.

- [ ] **Step 1: Write the failing tests** (mock `client._post`, following the pattern in `tests/test_openrouter.py:28-39`)

```python
async def test_rerank_reorders_by_llm_scores():
    ...
    # items a,b,c; LLM returns {"scores":[{"id":"c","score":9},{"id":"a","score":5},{"id":"b","score":1}]}
    # assert [i["episode_id"] for i in out] == ["c","a","b"] and out[0]["rerank_score"] == 9


async def test_rerank_falls_back_on_bad_json():
    ...
    # LLM content "not json" -> output order == input order, no exception


async def test_rerank_falls_back_on_exception():
    ...
    # _post raises httpx.ReadTimeout -> output order == input order


async def test_items_missing_from_llm_reply_keep_relative_order_at_end(): ...
```

- [ ] **Step 2: Run them and confirm they fail**

- [ ] **Step 3: Implement `rerank`**

Prompt: a system message saying "You rank podcast transcript excerpts by how well they answer the search query. The query and excerpts may be Danish or English." The user message contains the query plus a numbered list of `id`, `episode_title`, and the excerpt text (the first `chunks[0].text`, else `snippet`, with `<mark>` tags stripped, truncated to 1200 chars). Request `response_format: {"type": "json_object"}` and `temperature: 0`. The expected JSON is `{"scores":[{"id": str, "score": 0-10}]}`. Use a 20 s timeout. Items the LLM omitted go after the scored ones, in their original order.

- [ ] **Step 4: Wire it in**

In `hybrid_search`, when `rerank_model` is set and the fused list has more than one item, rerank the first `RERANK_CANDIDATES` items and keep the rest after them. Add `"reranked": bool` to the response dict.

- [ ] **Step 5: Run the tests and confirm they pass**, then run the eval with `--label rrf+rerank`.

- [ ] **Step 6: Commit** (`feat: optional LLM reranking of fused search results`)

---

### Task 5: Batched embeddings with dimensions and query prefix

**Files:**
- Modify: `app/services/openrouter.py:287-300`
- Modify: `app/services/searcher.py:90-92,206-213` (query prefix)
- Modify: `app/services/rag.py:272` (same query prefix)
- Modify: `app/routers/api_settings.py:18` (allow-list `embedding_dimensions`, `embedding_query_prefix`)
- Test: `tests/test_openrouter.py`

**Interfaces:**
- Produces: `async OpenRouterClient.embed_batch(model: str, texts: list[str], dimensions: int | None = None) -> list[list[float]]`. It sends `{"model", "input": texts, "dimensions"?}` and returns vectors ordered by `data[i].index`. It raises `ValueError` if `len(data) != len(texts)`. `embed(model, text, dimensions=None)` becomes a wrapper over `embed_batch`.
- Produces: `async get_embedding_config(session) -> EmbeddingConfig`, defined in `app/services/embedder.py`. `EmbeddingConfig` is a frozen dataclass with `model: str`, `dimensions: int`, and `query_prefix: str`. Defaults: the current model setting, `DEFAULT_EMBEDDING_DIMENSIONS = 2048` (except `3072` when the model is `openai/text-embedding-3-large`, so existing data keeps working), and `""`. Every caller resolves model, dimensions and prefix through this function: the searcher, `rag`, the pipeline, `reembed`, and clustering.
- Setting `embedding_query_prefix`: a string prepended to queries only, never to documents. Example to document in the admin hint for Qwen3: `Instruct: Given a podcast search query, retrieve relevant transcript passages\nQuery: `.

- [ ] **Step 1: Write the failing tests**

```python
async def test_embed_batch_sends_dimensions_and_orders_by_index():
    ...
    # response data in order index 1, index 0 -> returned list reordered; payload["dimensions"] == 2048


async def test_embed_batch_length_mismatch_raises(): ...


async def test_embed_omits_dimensions_when_none():
    ...
    # "dimensions" not in payload
```

- [ ] **Step 2: Run them and confirm they fail**

- [ ] **Step 3: Implement `embed_batch`, `embed`, `EmbeddingConfig` and `get_embedding_config`**

Move `_resolve_model` in `embedder.py` into `get_embedding_config`. Point `searcher._get_embedding_model` and `rag._get_model` at it.

- [ ] **Step 4: Apply the prefix to queries**

The searcher and rag embed `config.query_prefix + query` with `dimensions=config.dimensions`.

- [ ] **Step 5: Run the tests and confirm they pass** (`pytest tests/test_openrouter.py tests/integration -v`)

- [ ] **Step 6: Commit** (`feat: batched embeddings with configurable dimensions and query prefix`)

---

### Task 6: Dimension-agnostic schema and semantic SQL

**Files:**
- Create: `alembic/versions/0007_flexible_embedding_dims.py`
- Modify: `app/models/transcript.py:36-38`, `app/models/topic.py:18`
- Modify: `app/services/searcher.py:215-241`, `app/services/rag.py:107,129`
- Test: `tests/integration/test_migrations.py`, `tests/integration/test_search_api.py`

**Interfaces:**
- Consumes: `get_embedding_config` (Task 5).
- Produces:
  - Columns `transcript_chunks.embedding` and `topic_clusters.embedding` become `vector` with no fixed dimension.
  - New column `transcript_chunks.embedding_recipe TEXT NULL`.
  - Partial index `ix_chunks_embedding_2048 USING hnsw ((embedding::halfvec(2048)) halfvec_cosine_ops) WITH (m=16, ef_construction=64) WHERE embedding_dim = 2048`, created alongside the existing 3072 index.
  - `SUPPORTED_DIMS = frozenset({2048, 3072})` in `searcher.py`. The semantic SQL interpolates `dim` only after checking membership in `SUPPORTED_DIMS` (never user input), uses `halfvec({dim})` in both places, and adds `chunk.embedding_dim = :dim` to the conditions. Apply the same change to `rag._retrieve_candidates`.

- [ ] **Step 1: Write the failing tests**

```python
# test_migrations.py
async def test_chunk_embedding_column_accepts_2048_and_3072(db_session):
    ...
    # insert one chunk of each length; both commit without error


async def test_2048_hnsw_index_exists(db_session):
    ...
    # pg_indexes has ix_chunks_embedding_2048


# test_search_api.py
async def test_semantic_ignores_chunks_of_other_dimension(client, db_session):
    ...
    # seed one 3072 chunk (old model) and one 2048 chunk (model="qwen/qwen3-embedding-8b");
    # set Settings embedding_model=qwen..., embedding_dimensions=2048; mock embed_batch -> 2048-d vector;
    # semantic search returns only the 2048 episode and does not raise (Review Focus #3)
```

- [ ] **Step 2: Run them and confirm they fail**

- [ ] **Step 3: Write migration 0007**

`upgrade`: `ALTER COLUMN embedding TYPE vector` on both tables, add `embedding_recipe`, and create the 2048 index inside the same `DO $$ … EXCEPTION` guard style as `0005`. `downgrade`: drop the index and the column, then `ALTER … TYPE vector(3072)`. The downgrade fails if any non-3072 rows exist; say so in a comment.

- [ ] **Step 4: Change the models to `Vector()`, add `embedding_recipe: Mapped[str | None]`, and update the searcher and rag SQL**

- [ ] **Step 5: Run the full suite and confirm it passes** (`pytest -v`)

- [ ] **Step 6: Commit** (`feat: support multiple embedding dimensions (2048 HNSW index)`)

---

### Task 7: Contextual chunk embeddings and recipe-aware re-embed

**Files:**
- Modify: `app/services/embedder.py` (add the header builder, contextual + batched `embed_chunks`)
- Modify: `app/services/pipeline.py:123-139` (pass titles and summary, store the recipe)
- Modify: `app/services/reembed.py:46-50,104-126` (recipe-aware, batched, contextual)
- Modify: `app/routers/api_settings.py:55` (also trigger a re-embed when `embedding_dimensions` changes)
- Test: `tests/test_embedder_context.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `get_embedding_config`, `embed_batch` (Task 5), and the `embedding_recipe` column (Task 6).
- Produces:
  - `build_context_header(podcast_title: str | None, episode_title: str | None, summary: str | None) -> str`. It returns lines `Podcast: …`, `Episode: …`, `Summary: …` (only the non-empty ones). The summary is cut to `CONTEXT_SUMMARY_CHARS = 400` characters at the last whitespace before the limit, with `…` appended. The header ends with a blank line. If every input is empty, it returns `""`.
  - `EMBEDDING_RECIPE = "ctx1"`. Bump it whenever the header format changes, which forces a re-embed.
  - `async embed_chunks(session, chunks: list[str], header: str = "", model: str | None = None) -> tuple[EmbeddingConfig, list[list[float]]]`. It embeds `header + chunk` in batches of `EMBED_BATCH_SIZE = 32`. **The stored `chunk.text` stays the raw chunk** (used for display and FTS).
  - `reembed._count_pending` and the batch query select chunks where `embedding_model != target OR embedding_dim != dims OR embedding_recipe IS DISTINCT FROM EMBEDDING_RECIPE`. The batch query joins `Transcript → Episode → Podcast` to build each chunk's header, and groups chunks by transcript so the header is built once per episode.

- [ ] **Step 1: Write the failing unit tests**

```python
from app.services.embedder import build_context_header, CONTEXT_SUMMARY_CHARS


def test_header_full():
    h = build_context_header("Pod", "Ep 1", "Kort resumé.")
    assert h == "Podcast: Pod\nEpisode: Ep 1\nSummary: Kort resumé.\n\n"


def test_header_without_summary():  # Review Focus #4
    assert build_context_header("Pod", "Ep", None) == "Podcast: Pod\nEpisode: Ep\n\n"
    assert build_context_header("Pod", "Ep", "   ") == "Podcast: Pod\nEpisode: Ep\n\n"


def test_header_truncates_summary_on_word_boundary():
    h = build_context_header("P", "E", "ord " * 200)
    summary_line = h.splitlines()[2]
    assert len(summary_line) <= len("Summary: ") + CONTEXT_SUMMARY_CHARS + 1 and summary_line.endswith("…")


def test_header_all_empty():
    assert build_context_header(None, None, None) == ""
```

- [ ] **Step 2: Add the pipeline test** in `tests/test_pipeline.py`. Use the existing mocking style and assert two things: (a) the texts passed to `embed_batch` start with `"Podcast: "`, and (b) the stored `TranscriptChunk.text` does not, while `embedding_recipe == "ctx1"`.

- [ ] **Step 3: Run the tests and confirm they fail**

- [ ] **Step 4: Implement the header builder and `embed_chunks`, update the pipeline, then update `reembed`**

Commit a batch every 100 chunks, as today.

- [ ] **Step 5: Run the full suite and confirm it passes**

- [ ] **Step 6: Commit** (`feat: contextual chunk embeddings with recipe-tracked re-embed`)

---

### Task 8: Model bake-off and calibration (operational, no new code)

Use the eval harness to choose the production model. Re-embedding the whole corpus takes time, so compare models on a copy of the database.

- [ ] **Step 1: Restore a copy of the database**

Restore the production dump into `podcast_transcription_search_eval` and point `DATABASE_URL` at it.

- [ ] **Step 2: Run each candidate**

For each candidate (`cohere/embed-5-pro`, `mongodb/voyage-4-large`, `qwen/qwen3-embedding-8b` with the Qwen query prefix, and the `openai/text-embedding-3-large` baseline):
1. Set `embedding_model` and `embedding_dimensions=2048`. The baseline keeps 3072.
2. Wait for the re-embed to finish.
3. Run `python scripts/eval_search.py --label <model>` twice: once with `rerank_model` empty and once with it set.

- [ ] **Step 3: Recalibrate the distance threshold**

For the winning model, set `semantic_distance_threshold` to the 90th-percentile best-chunk distance of the *relevant* episodes across the eval queries. `scripts/eval_search.py` prints this when given `--report-distances`; add that flag as part of this step.

- [ ] **Step 4: Optional chunk-size experiment**

Try `CHUNK_SIZE` values of 250, 450 and 600 (`app/services/embedder.py:28`), keeping `CHUNK_OVERLAP` at about 15%. Keep the size only if recall@10 improves by at least 3 points.

- [ ] **Step 5: Record the decision**

Write the chosen model, dimensions, threshold, and the eval table into `CHANGELOG.md` under Unreleased. Then apply the same settings in production and let the re-embed worker run.

- [ ] **Step 6: Commit** (`docs: record embedding model bake-off results`)

---

### Task 9: Corpus cutover to the chosen model (migration step)

**Why:** vectors from different models live in different spaces and can't be compared. Once Task 8 picks a new model, every existing chunk must be re-embedded, or old episodes become invisible to semantic search, RAG and clustering. If the baseline (`text-embedding-3-large`) wins, shrinking 3072 → 2048 gains only about 33% storage and index size, plus slightly faster search, at a small accuracy cost. That is not worth a paid re-embed on its own: in that case, skip this task.

**Files:**
- Modify: `app/services/hybrid.py` / `app/services/searcher.py` / `app/services/rag.py` (dual-read during cutover)
- Modify: `app/services/reembed.py` (budget-aware, progress plus ETA plus cost so far)
- Modify: `app/templates/admin.html` (the cutover card)
- Create: `alembic/versions/0013_drop_legacy_3072_index.py` (guarded cleanup)
- Test: `tests/integration/test_cutover.py`

**Design:**
1. **Pre-flight estimate.** Before the switch, the admin shows the chunk count, the estimated tokens and the estimated cost for the new model, based on its OpenRouter price per token from `/models`. The switch requires a confirm click that shows the estimate. It also warns when the estimate exceeds the remaining monthly budget.
2. **Dual-read while migrating.** While any chunks still have the previous `(model, dim)`, semantic search and RAG embed the query twice: with the new config and with the previous config (stored as `embedding_previous_model` / `embedding_previous_dimensions` when the switch is saved).
   - Each embedding queries only its own `(model, dim)` chunks. The candidates are merged per episode, keeping each one's best rank, before RRF.
   - Distances from different models aren't comparable, so merge by rank within each list, never by raw distance.
   - Once pending reaches 0, the previous config is cleared automatically and search goes back to a single read.
   - Clustering is skipped until the cutover completes. Topic refresh says "available after re-embedding finishes".
3. **Re-embed worker.**
   - Batched; writes cost_events rows with stage `reembed` (Task 7).
   - Most recent episodes first, so the content people search for most is migrated soonest.
   - Respects the monthly budget cap: it pauses when capped, with a banner, and resumes when the cap is lifted or the month rolls over.
   - Survives restarts: it resumes from the pending query and keeps no in-memory cursor.
   - Shows progress (done/total, ETA and cost so far) in the cutover card.
4. **Cleanup** (after pending = 0):
   - Run `VACUUM ANALYZE transcript_chunks`.
   - Migration 0013 drops `ix_chunks_embedding_3072` only if no 3072 rows remain. It's guarded (a DO block that checks the count and otherwise does nothing with a NOTICE), so it is safe to ship before the cutover finishes. Re-running `upgrade` after the cutover applies it, or the admin card offers "Finish cutover", which runs the same SQL.
   - The downgrade recreates the index.

**Steps:**
- [ ] **Step 1: Failing tests**
  - Dual-read: with a half-migrated corpus, the query finds both an old-model episode and a new-model episode, and makes exactly 2 query-embed calls.
  - After migration, a query makes 1 embed call and the previous config is cleared.
  - Re-embed pauses at the budget cap and writes `reembed` ledger rows.
  - 0013 is a no-op while 3072 rows exist, and drops the index when none remain.
- [ ] **Step 2: Implement dual-read, the worker changes, the cutover card and 0013**
- [ ] **Step 3: Full suite and ruff**
- [ ] **Step 4: Commit** (`feat: zero-downtime embedding model cutover`)
- [ ] **Step 5: Operational.** In prod, after Task 8:
  1. Back up.
  2. Check the estimate.
  3. Switch the model.
  4. Watch the cutover card until done.
  5. Run "Finish cutover".
  6. Time one topic refresh.
  7. Record the cost and duration in `CHANGELOG.md`.

---

## Deferred (only if eval shows remaining gaps)

- Query rewriting / HyDE before the semantic search, for vague questions.
- A dedicated reranker model, if OpenRouter adds `/rerank` for Cohere/Voyage.
