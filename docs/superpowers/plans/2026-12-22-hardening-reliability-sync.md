# Hardening, Reliability & Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every verified finding from the 2026-12-22 code review. That means: make the public portals safe to expose to the internet, make syncing reliable and visible (including a "Sync now" button), clean up the architecture, fix the performance problems, and add a set of small features.

**Architecture:**
- Portals get their own read-only, server-scoped API layer, so they never share admin routers again.
- All settings reads go through one `SettingsService`.
- All source syncing (scheduled and manual) goes through one `app/services/sync.py`. It has per-source locking, records each source's health, and retries failed sources with backoff.
- Pipeline and queue changes make processing restart-safe and memory-bounded.

**Tech Stack:** Python 3.12, FastAPI, SQLAlchemy async, Alembic, PostgreSQL/pgvector, APScheduler, Alpine.js templates, pytest + pytest-asyncio + pytest-httpx.

**Spec:** The code review of 2026-12-22 (security, architecture, performance/features), with these decisions from the user:
1. The admin panel stays reachable from the whole LAN, which the user considers secure. Admin auth stays optional and we do **not** rebind its port.
2. If anything is exposed externally, it is **only the portals**. Portals must therefore be safe on the internet.
3. "Sync now" is wanted.

Search-quality work is in a separate plan: `docs/superpowers/plans/2026-12-22-search-quality.md`. Execute **this plan first**. Task 9 here creates the `SettingsService`, which the search plan's `get_embedding_config` should be built on.

## Global Constraints

- No new runtime dependencies, except where a task names one explicitly.
- Every portal request is scoped on the server to `Portal.podcast_ids`. A `podcast_ids` value sent by the client may only narrow the scope, never widen it.
- When `Portal.podcast_ids` is empty, it means **all podcasts** (current behaviour, kept).
- Portals expose only GET routes, plus exactly one POST (`/api/insights/rag`), which is rate-limited.
- Rate limits: portal RAG is 10 requests/min/IP, portal search is 60 requests/min/IP, portal login is 5 failures per 15 min per IP, then 15 min of `429`.
- Portal session lifetime is 30 days (`max_age=2_592_000`).
- Download caps: RSS feed body 20 MB, audio 2 GB, image upload 5 MB.
- Allowed upload extensions: `.jpg .jpeg .png .webp`. Allowed `image_type` values: `background`, `secondary`.
- Retry backoff for failed sources: 5, 15, 60, 120 minutes, then back to the normal interval.
- Episode auto-retry: at most 3 attempts, with delays of 10 min, 1 h, 6 h.
- Default source poll interval: 360 minutes (the current 6 h).
- `ruff check .` and `pytest` must pass after every task.

## Review Focus

1. **A portal whose podcast list is empty** must still see all podcasts in search, episodes and topics, and must still be denied every admin route. Test in Task 1.
2. **A crafted `podcast_ids` param on a portal** (`?podcast_ids=<other podcast>`) must return no results from outside the portal's scope, and must not error. Test in Task 1.
3. **A transcript containing `<script>`, `<img onerror>` or `&lt;` entities** must render as literal text with highlights still working, in both admin and portal views. Test in Task 3.
4. **A scheduled sync and a "Sync now" on the same source at the same time** must not create duplicate episodes. The second call returns `already_running`. Test in Task 6.
5. **App restart while 2 episodes are mid-transcription** must leave both re-queued and processed without any manual action. Test in Task 11.

---

## Phase A: Portal security (do first)

### Task 1: Portal-only, server-scoped read API

**Files:**
- Create: `app/routers/portal_api.py`
- Modify: `app/portal_server.py:78-88` (stop including `api_search`, `api_episodes`, `api_insights`; include `portal_api.router`)
- Modify: `app/routers/api_episodes.py`, `app/routers/api_insights.py`, `app/routers/api_search.py` (extract their GET handler bodies into plain functions the portal router can call)
- Test: `tests/integration/test_portal_api.py`

**Interfaces:**
- Produces: `scope_podcast_ids(portal_ids: list[str], requested: list[str] | None) -> list[str] | None`. Rules:
  - empty portal list → return `requested`, i.e. all podcasts;
  - otherwise → the intersection of the two;
  - if the intersection is empty but the portal list isn't, return a sentinel `[]` that the search and list functions treat as "no results".
- Produces: `portal_api.router` with only these routes:
  - `GET /api/search`
  - `GET /api/episodes`
  - `GET /api/episodes/{id}` (404 if the episode's podcast is not in scope)
  - `GET /api/episodes/{id}/chunks` (same scope check)
  - `GET /api/insights/topics`
  - `GET /api/insights/topics/{id}/episodes`
  - `POST /api/insights/rag`

  These are the routes the portal templates use, as found with `grep fetch( app/templates/portal_*.html`. The portal id comes from `os.environ["PORTAL_ID"]`, as `portal_server.py:34` does today, and is cached in `app.state.portal_podcast_ids` by `load_portal_auth_state`.

- [ ] **Step 1: Write the failing tests**

```python
ADMIN_ROUTES = [
    ("post", "/api/episodes/process-all-pending"), ("post", "/api/episodes/process-batch"),
    ("post", "/api/episodes/reset-truncated"), ("post", f"/api/episodes/{UUID}/reset"),
    ("post", f"/api/episodes/{UUID}/process"), ("get", "/api/episodes/quality-stats"),
    ("post", "/api/insights/clusters/refresh"), ("post", "/api/insights/topics/create"),
    ("delete", f"/api/insights/topics/{UUID}"), ("get", "/api/settings"),
]

@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
async def test_admin_routes_absent_on_portal(portal_client, method, path):
    r = await getattr(portal_client, method)(path)
    assert r.status_code in (404, 405)

async def test_portal_search_ignores_out_of_scope_podcast(portal_client_scoped_to_A, seeded_A_and_B):
    r = await portal_client_scoped_to_A.get("/api/search", params={"q": "shared word", "podcast_ids": str(B_ID), "mode": "fts"})
    assert all(x["episode_id"] in A_EPISODE_IDS for x in r.json()["results"])

async def test_portal_episode_detail_out_of_scope_is_404(portal_client_scoped_to_A, seeded_A_and_B):
    assert (await portal_client_scoped_to_A.get(f"/api/episodes/{B_EPISODE_ID}")).status_code == 404

async def test_empty_portal_scope_sees_everything(portal_client_unscoped, seeded_A_and_B): ...
```

The `portal_client` fixtures build the app with `create_portal_app()` (or whatever function `portal_server.py` exports) and `PORTAL_ID` set to a seeded `Portal`, using `ASGITransport` like `tests/conftest.py`.

- [ ] **Step 2: Run the tests and confirm they fail**

Run `pytest tests/integration/test_portal_api.py -v`. Expected: the admin-route tests fail with 200/422 responses, and the scope test fails.

- [ ] **Step 3: Extract the reusable GET handler bodies**

Move the bodies into module-level `async def` functions, for example `list_episodes_query(db, podcast_ids, ...)`, and have the existing admin routes call them.

- [ ] **Step 4: Implement `portal_api.py` and swap the routers in `portal_server.py`**

- [ ] **Step 5: Run the tests and confirm they pass**

Also run `pytest tests/integration -v` to check that the admin routes still work.

- [ ] **Step 6: Commit** (`fix(security): portals get read-only, server-scoped API`)

---

### Task 2: Rate limiting, expiring sessions and login throttling for portals

**Files:**
- Create: `app/utils/ratelimit.py`
- Modify: `app/portal_server.py:54-67,109-140` (guard, login, cookie)
- Modify: `app/auth.py` (timed serializer, `password_fingerprint`)
- Modify: `app/routers/auth_ui.py:30-58` (admin login gets the same token/expiry handling; no lockout required)
- Test: `tests/test_ratelimit.py`, `tests/integration/test_auth_portal.py`

**Interfaces:**
- Produces: `class SlidingWindowLimiter(limit: int, window_s: int)` with `hit(key: str, now: float | None = None) -> bool`, which returns `False` when the limit is exceeded. It keeps state in memory, per process. That is acceptable because each portal is its own process.
- Produces: `ratelimit_dependency(limiter) -> Callable`, a FastAPI dependency that raises `HTTPException(429)` keyed by client IP. It honours `X-Forwarded-For` only when `settings.trust_proxy_headers` is true. Add that setting to `app/config.py` with default `False`.
- Produces in `app/auth.py`:
  - `make_session_token(payload: dict, password_hash: str) -> str`;
  - `read_session_token(token: str, password_hash: str, max_age: int) -> dict | None`.

  Both use `itsdangerous.URLSafeTimedSerializer` and embed `pw=sha256(password_hash)[:16]`, so changing the password invalidates existing sessions.
- Cookie: `httponly=True`, `samesite="lax"`, and `secure=request.url.scheme == "https"`, which also covers the scheme passed through from a reverse proxy.
- Login: compare the username with `hmac.compare_digest`.

- [ ] **Step 1: Write the failing tests**

```python
def test_limiter_blocks_after_limit():
    lim = SlidingWindowLimiter(limit=2, window_s=60)
    assert lim.hit("ip", now=0) and lim.hit("ip", now=1) and not lim.hit("ip", now=2)
    assert lim.hit("ip", now=61)

async def test_portal_login_locks_after_5_failures(portal_client_with_auth): ...   # 6th attempt -> 429
async def test_portal_rag_rate_limited(portal_client, mock_rag): ...               # 11th call/min -> 429
async def test_session_invalid_after_password_change(): ...                         # read_session_token -> None
async def test_session_expired(): ...                                               # max_age=0 -> None
```

- [ ] **Step 2: Run the tests and confirm they fail**
- [ ] **Step 3: Implement the limiter, then the token functions, then wire them into the portal and admin login**
- [ ] **Step 4: Run the tests and confirm they pass**

Existing users will be logged out once, because the token format changes. Note this in `CHANGELOG.md`.

- [ ] **Step 5: Commit** (`fix(security): rate limits, expiring sessions, login throttling`)

---

### Task 3: Remove stored XSS from transcript and snippet rendering

**Files:**
- Create: `app/static/js/highlight.js` (shared helpers)
- Modify: `app/templates/episode.html:30,64-72`, `app/templates/portal_episode.html:130,138,204-225`, `app/templates/search.html:85`, `app/templates/portal_home.html:247`, `app/templates/base.html` (load the script)
- Modify: `app/services/searcher.py:138-140` (`ts_headline` markers)
- Test: `tests/integration/test_search_api.py`, `tests/js/highlight.test.html` (manual check page; there is no JS test runner)

**Interfaces:**
- Server: `ts_headline` uses `StartSel=\u0002, StopSel=\u0003`. The Python side then runs `html.escape()` on the result and replaces `\u0002` with `<mark>` and `\u0003` with `</mark>`. This lives in a new helper, `safe_headline(raw: str) -> str`, in `searcher.py`.
- Client: `window.escapeHtml(s: string): string` and `window.highlightText(text: string, terms: string[]): string`. `highlightText` escapes first, then wraps the regex-escaped terms in `<mark>`. Every `x-html` that renders transcript, chunk or snippet text must go through one of these helpers. Snippets from the server are already safe.

- [ ] **Step 1: Write the failing test**

```python
async def test_fts_snippet_is_escaped(client, db_session):
    await _seed_ready_episode(db_session, text_body='hello <img src=x onerror=alert(1)> world')
    await db_session.commit()
    s = (await client.get("/api/search", params={"q": "hello", "mode": "fts"})).json()["results"][0]["snippet"]
    assert "<img" not in s and "&lt;img" in s and "<mark>hello</mark>" in s
```

- [ ] **Step 2: Run it and confirm it fails**
- [ ] **Step 3: Implement `safe_headline` and use it in `search_fts`**
- [ ] **Step 4: Run it and confirm it passes**
- [ ] **Step 5: Add the JS helpers and replace every unsafe `x-html` source**

Verify with `grep -n 'x-html' app/templates/*.html`. Every remaining hit must render either a helper result or a server-escaped field, and each one gets a short comment saying which. Then check by hand: seed an episode whose transcript contains `<b>x</b><script>alert(1)</script>`, open it in the admin episode page and in the portal episode page, and confirm the tags show as literal text and highlighting still works.

- [ ] **Step 6: Commit** (`fix(security): escape transcript text before highlighting`)

---

### Task 4: Safe portal image upload, size-capped downloads, SSRF guard

**Files:**
- Create: `app/utils/net.py`
- Modify: `app/routers/api_portals.py:194-211`
- Modify: `app/adapters/rss.py:14-15`, `app/adapters/abs.py:236-257` (the audio stream)
- Modify: `app/routers/api_settings.py:242-254` (generic error text)
- Test: `tests/test_net.py`, `tests/integration/test_portals_upload.py`

**Interfaces:**
- Produces: `assert_public_http_url(url: str) -> None`. It raises `UnsafeURLError` for any scheme other than http/https, and for hosts that resolve to loopback, private, link-local or metadata (169.254.0.0/16) addresses. Apply it **only to RSS feed URLs and RSS-supplied audio URLs**. ABS URLs are admin-configured LAN addresses, so they are deliberately exempt, which fits the trusted-LAN decision.
- Produces: `async stream_to_file(client: httpx.AsyncClient, url: str, dest: Path, max_bytes: int) -> int`. It raises `DownloadTooLargeError` once `Content-Length` or the running byte count passes `max_bytes`. Task 13 reuses it.
- Upload: reject an `image_type` outside `{background, secondary}` with 422, and an extension outside the allowed set with 422. Check magic bytes: JPEG `FF D8 FF`, PNG `89 50 4E 47`, WEBP `RIFF....WEBP`. Read at most 5 MB + 1 byte, and return 413 if more arrives.
- `test_abs_connection` returns `{"ok": false, "error": "Connection failed"}`. The details go to the log.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1/x", "http://10.0.0.5/feed", "http://169.254.169.254/latest"])
def test_unsafe_urls_rejected(url):
    with pytest.raises(UnsafeURLError): assert_public_http_url(url)

async def test_stream_to_file_enforces_cap(httpx_mock, tmp_path): ...   # 2 KB body, max 1 KB -> DownloadTooLargeError, partial file removed
async def test_upload_rejects_svg(client, portal): ...                  # .svg -> 422
async def test_upload_rejects_bad_image_type(client, portal): ...       # image_type="../x" -> 422
async def test_upload_rejects_fake_png(client, portal): ...             # .png with html bytes -> 422
```

- [ ] **Step 2: Run the tests and confirm they fail**
- [ ] **Step 3: Implement `net.py`, then apply it in the RSS adapter, the upload route and the settings error path**
- [ ] **Step 4: Run the tests and confirm they pass**
- [ ] **Step 5: Commit** (`fix(security): upload validation, download caps, SSRF guard for RSS`)

---

### Task 5: Admin hygiene that still matters on a trusted LAN

**Files:**
- Modify: `app/routers/api_settings.py:35-38` and the PUT handler, `app/templates/admin.html` (key inputs)
- Modify: `app/main.py` (CSRF-lite middleware)
- Modify: `app/routers/api_insights.py:194-197` (bind the vector as a parameter)
- Modify: `Dockerfile` (`uv sync --frozen`), `docker-compose.yml` (DB credentials from `.env`; pin images by tag)
- Test: `tests/integration/test_settings_api.py`

**Interfaces:**
- `GET /api/settings` returns secret keys (`openrouter_api_key`, `abs_api_key`) as `{"value": "", "is_set": true, "hint": "…abcd"}`. A PUT with an empty or unchanged value leaves the stored secret untouched. The admin UI shows a placeholder `••••abcd`.
- CSRF-lite: for non-GET requests to `/api/*` on the admin app, reject with 403 unless `Origin` is missing or matches `Host`. Missing is allowed so that curl and scripts keep working. This blocks drive-by form posts from other websites without breaking LAN use.

- [ ] **Step 1: Write the failing tests**: key masking, a PUT that preserves the key, and a cross-origin POST returning 403
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run them and confirm they pass, then run `docker compose build` and confirm it succeeds**
- [ ] **Step 5: Commit** (`fix(security): mask secrets, origin check, pinned build`)

---

## Phase B: Sync reliability and "Sync now"

### Task 6: Unified sync service with locking and source health

**Files:**
- Create: `app/services/sync.py`
- Create: `alembic/versions/0008_source_health.py`
- Modify: `app/models/source_config.py`
- Modify: `app/services/abs_poller.py`, `app/services/rss_poller.py` (return results, batch the duplicate check, accept a shared adapter)
- Modify: `app/main.py:160-173` (scheduler jobs)
- Test: `tests/integration/test_sync.py`

**Interfaces:**
- `SourceConfig` gets these new columns:
  - `last_success_at` (timestamptz, null)
  - `last_error` (text, null)
  - `last_error_at` (timestamptz, null)
  - `consecutive_failures` (int, default 0)
  - `next_retry_at` (timestamptz, null)
  - `poll_interval_minutes` (int, default 360)
  - `last_result_new` (int, default 0)
  - `last_result_skipped` (int, default 0)
- `@dataclass SyncResult(source_id: str, status: Literal["ok","error","already_running"], new: int = 0, skipped: int = 0, error: str | None = None)`
- `async sync_source(source_id: uuid.UUID) -> SyncResult`. It takes a per-source `asyncio.Lock` and returns `already_running` immediately if the lock is held. It dispatches on `source_type` (`"rss"` → `poll_feed`, `"abs"` → `poll_abs_source`). Afterwards it updates the health columns:
  - **Success:** reset failures, set `last_success_at`, clear `next_retry_at`.
  - **Failure:** increment `consecutive_failures`, then set `next_retry_at = now + BACKOFF[min(n-1, 3)]`, where `BACKOFF = [5, 15, 60, 120]` minutes.
- `async sync_due_sources() -> list[SyncResult]`. It syncs enabled sources where either:
  - `next_retry_at <= now`, or
  - `next_retry_at is null` and (`last_polled_at` is null or `last_polled_at + poll_interval_minutes <= now`).
- `async sync_all() -> list[SyncResult]`, protected by a global lock.
- `get_sync_state() -> dict` returns `{"running": bool, "started_at": iso|None, "results": [SyncResult as dict]}` for the most recent `sync_all`.
- The pollers' return value changes to `(new: int, skipped: int)`, and they raise on failure instead of swallowing it. Duplicate checking loads the set of existing guids with one `select(Episode.guid)`.
- The scheduler: replace the two 6-hour jobs with a single `sync_due_sources` job every 5 minutes (`max_instances=1, coalesce=True`).

- [ ] **Step 1: Write the failing tests**

```python
async def test_concurrent_sync_same_source_returns_already_running(seeded_rss_source, slow_poll): ...
    # gather(sync_source(id), sync_source(id)) -> statuses == {"ok","already_running"}; episode count unchanged on 2nd

async def test_failure_sets_backoff(seeded_rss_source, failing_poll): ...
    # 1st failure -> next_retry_at ≈ now+5min, consecutive_failures==1, last_error set
    # 2nd -> +15min

async def test_success_clears_failure_state(...): ...

async def test_sync_due_selects_by_interval_and_retry(...): ...

async def test_abs_dispatch_used_for_abs_source(...): ...   # poll_abs_source called, poll_feed not
```

- [ ] **Step 2: Run the tests and confirm they fail**
- [ ] **Step 3: Write the migration, update the model, add `sync.py`, refactor the pollers, change the scheduler job**
- [ ] **Step 4: Run the tests and confirm they pass, then run `pytest tests/integration/test_migrations.py`**
- [ ] **Step 5: Commit** (`feat: unified sync service with locking, health and backoff`)

---

### Task 7: Fix the ABS poller (DB credentials, no play sessions for known episodes, skipped episodes visible)

**Files:**
- Modify: `app/adapters/abs.py:100-160` (discovery), `:236-257` (fetch)
- Modify: `app/services/abs_poller.py:45`
- Modify: `app/services/pipeline.py:59-65`, `app/routers/api_abs.py:30-40` (use the shared helper)
- Test: `tests/test_abs_adapter.py`, `tests/integration/test_sync.py`

**Interfaces:**
- Consumes: `SettingsService` from Task 9. If Task 9 isn't done yet, put `get_abs_adapter` in `app/adapters/abs.py` reading `Setting` directly, and switch it over later.
- Produces: `async get_abs_adapter(session) -> ABSSourceAdapter`, which uses the DB `abs_url`/`abs_api_key` and falls back to env.
- `discover_new(abs_item_id, known_guids: set[str]) -> DiscoveryResult(episodes: list[EpisodeMetadata], skipped: list[tuple[str, str]])`, where each skipped entry is `(guid, reason)`. It must **not** call `get_play_info` during discovery. Audio URLs are resolved lazily in `fetch_audio` from `abs_episode_id`. Episodes without audio according to the item JSON (`audioFile` missing) are returned in `skipped`.
- The poller inserts skipped episodes with `status="unavailable"` and an `error_message` holding the reason. On a later poll, if such an episode now has audio, it is set back to `new`.
- `fetch_audio`: 4 attempts, backoff 2/4/8 s plus jitter, retrying on `httpx.TransportError` and on status codes 502/503/504.

- [ ] **Step 1: Write the failing tests** (pytest-httpx):
  - discovery with 3 episodes, 2 of them known, makes **zero** `/play` calls;
  - an episode with no `audioFile` ends up in `skipped`;
  - the poller uses the DB-stored `abs_url`;
  - `fetch_audio` retries on 503 and then succeeds.
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run them and confirm they pass**
- [ ] **Step 5: Commit** (`fix: ABS poller uses DB settings, no per-episode play sessions, records skipped episodes`)

---

### Task 8: "Sync now" endpoints and UI

**Files:**
- Create: `app/routers/api_sync.py` (registered in `app/main.py`; **not** on portals)
- Modify: `app/routers/api_podcasts.py:154-168` (the existing poll endpoint delegates to `sync_source`, for every source of the podcast)
- Modify: `app/templates/podcast_detail.html:40`, `app/templates/library_detail.html`, `app/templates/admin.html`
- Test: `tests/integration/test_sync_api.py`

**Interfaces:**
- `POST /api/sources/{id}/sync` returns `SyncResult` as JSON (synchronous).
- `POST /api/podcasts/{id}/poll` stays at the same path for backward compatibility. It runs `sync_source` for each of the podcast's source configs and returns `{"results": [...]}`. This fixes the `scalar_one_or_none` crash when a podcast has several sources.
- `POST /api/sync` starts `sync_all()` as a background task. It returns 202 `{"status": "started"}`, or 409 `{"status": "already_running"}`.
- `GET /api/sync/status` returns `get_sync_state()`, plus `next_scheduled_at` from `scheduler.get_job("sync_due").next_run_time` and a per-source summary: `{id, podcast_title, source_type, last_success_at, last_error, consecutive_failures, next_retry_at}`.
- UI:
  - **Podcast page:** the button is labelled "Sync now". While syncing it shows a spinner, then "3 new · 1 skipped" or the error text in red.
  - **Library page and Admin page:** a "Sync all" button that polls the status every 2 s while it's running. When done, it shows "Last synced X ago · next check in Y".
  - **Sources table (admin):** a health badge per source, green "OK" or red "Failing (3×) – retry in 12 min" with the error in a tooltip.

- [ ] **Step 1: Write the failing tests**: one test per endpoint, covering the 409 when already running, the multi-source podcast poll, and confirming that `/api/sync` is absent on the portal app
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Implement the router, then the templates**
- [ ] **Step 4: Run them and confirm they pass, then check by hand that clicking "Sync now" on Vildt Naturligt shows a result**
- [ ] **Step 5: Commit** (`feat: Sync now buttons and sync status`)

---

## Phase C: Architecture

### Task 9: SettingsService (single source of truth for settings)

**Files:**
- Create: `app/services/settings_service.py`
- Modify: every raw `session.get(Setting, …)` caller. Find them with `grep -rn "session.get(Setting\|db.get(Setting" app`. They include `searcher.py:75-92`, `embedder.py:142-146`, `rag.py:83-96`, `clustering.py:74`, `api_insights.py:175`, `pipeline.py:59-65`, and `openrouter.get_api_key`.
- Modify: `app/config.py` (remove the import-time "missing key" warning; warn on first use if neither env nor DB has a value)
- Test: `tests/integration/test_settings_service.py`

**Interfaces:**
- `class SettingsService(session)` with these methods:
  - `async get_str(key, default="") -> str`: DB value if not empty, else env (`settings.<key>` if that attribute exists), else `default`;
  - `async get_int(key, default) -> int` and `get_float(key, default) -> float`: on a bad value, log a warning and return `default`;
  - `async set(key, value) -> None`.
- Constants module `app/services/setting_keys.py` holds all key names and defaults. It is the only place `DEFAULT_EMBEDDING_MODEL` is defined.
- `async get_embedding_model(session) -> str` is defined once, and all five former callers use it. Empty means default everywhere, which fixes the clustering and insights mismatch.

- [ ] **Step 1: Write the failing tests**: DB value wins, an empty DB value falls back to env and then to the default, and a bad int returns the default. Also: clustering with an empty `embedding_model` setting selects chunks.
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Implement, then replace the callers one file at a time**
- [ ] **Step 4: Run the full suite and confirm it passes**
- [ ] **Step 5: Commit** (`refactor: single SettingsService; fix empty embedding_model in clustering`)

---

### Task 10: Database integrity (cascades, constraints, Alembic owns the schema)

**Files:**
- Create: `alembic/versions/0009_cascades_and_constraints.py`
- Modify: `app/models/*.py` (`ondelete="CASCADE"` on the FKs listed below; `Setting.value` non-null with default `''`)
- Modify: `app/main.py:60-118,146-156` (remove `create_all` and the dedup-at-startup)
- Test: `tests/integration/test_migrations.py`

**Interfaces:**
- Add `ON DELETE CASCADE` to `episodes.podcast_id`, `transcripts.episode_id`, `transcript_chunks.transcript_id`, `source_configs.podcast_id` and `episode_topics.episode_id`.
- Add `CheckConstraint` `episodes.status IN (...)`. Build the list from every status the code assigns (`grep -rn "status = \"\|status=\"" app`), plus `unavailable` from Task 7.
- The startup ABS dedup moves into the migration as a one-off data step (copy the SQL logic from `main.py:60-118`).
- Tests still use `alembic upgrade head`, as they already do. `create_all` is removed from app startup.

- [ ] **Step 1: Write the failing tests**: deleting a podcast with episodes, transcripts, chunks and topic links succeeds and leaves no orphans; an invalid status insert raises `IntegrityError`.
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Write the migration, then update the models and the startup code**
- [ ] **Step 4: Run the tests, then the migration round-trip (`alembic downgrade -1 && alembic upgrade head` on the test DB), and confirm both pass**
- [ ] **Step 5: Commit** (`refactor: DB cascades and status constraint; Alembic owns schema`)

---

### Task 11: Restart-safe queue, error visibility and automatic retries

**Files:**
- Create: `alembic/versions/0010_episode_retry.py`
- Modify: `app/services/queue_manager.py:82,91-97,115-131`
- Modify: `app/services/pipeline.py:24` (remove the duplicate semaphore) and both `except Exception: pass` blocks
- Modify: `app/models/episode.py`
- Test: `tests/integration/test_queue.py`

**Interfaces:**
- `Episode` gets `retry_count` (int, default 0) and `next_retry_at` (timestamptz, null).
- `EpisodeQueue.start()` resets running rows to `new` (as today) and then calls `enqueue_all_pending()`.
- `stale_check()`:
  - **Stale timeout:** use `max(STAGE_TIMEOUTS.values()) + 10 min` instead of 30 min.
  - **Re-enqueue:** after resetting rows, call `enqueue_all_pending()`.
  - **Retry errors:** also re-enqueue `error` episodes where `retry_count < 3 and next_retry_at <= now` and the error is transient. Transient means the error message starts with the `download:` / `http5xx:` / `timeout:` prefix that the pipeline now writes.
- On failure, the pipeline increments `retry_count`, sets `next_retry_at = now + [10m, 1h, 6h][retry_count-1]`, and writes the stage-prefixed `error_message`.
- Logging: use `logger.exception` everywhere a failure is caught. No bare `pass` is left behind.

- [ ] **Step 1: Write the failing tests**: two episodes in `transcribing`, then `start()` → both are queued; a transient error leads to a retry after `next_retry_at`; a 4th failure is not retried; a non-transient error is not retried.
- [ ] **Step 2: Run them and confirm they fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run them and confirm they pass**
- [ ] **Step 5: Commit** (`fix: queue recovers after restart; bounded auto-retry; no swallowed errors`)

---

### Task 12: Test coverage for untested paths

**Files:** Create `tests/integration/test_rss_poller.py`, `tests/integration/test_reembed.py`, `tests/integration/test_rag.py`, `tests/integration/test_portal_manager.py`

The pollers, queue and portal API were already covered in Tasks 1, 6, 7 and 11. This task adds tests for:
- **RSS poller:** new items are inserted, known items are skipped, and a malformed feed records `last_error`.
- **Re-embed:** it resumes after cancellation, and chunks already on the target model are skipped.
- **RAG:** a threshold filter with no hits gives a polite "no sources" answer without calling the LLM, with the OpenRouter call mocked.
- **Portal manager:** start/stop of a portal process updates its state. Mock the subprocess.

- [ ] **Step 1: Write the tests** (they should pass against the current code; any failure is a real bug, so fix it in this task)
- [ ] **Step 2: Run `pytest -v` and confirm everything passes**
- [ ] **Step 3: Commit** (`test: cover pollers, reembed, rag, portal manager`)

---

## Phase D: Performance

### Task 13: Stream audio to disk instead of holding it in memory

**Files:**
- Modify: `app/adapters/base.py` and `app/adapters/abs.py:236-257` (`fetch_audio(...) -> Path`, writing into `settings.audio_temp_dir`); also the RSS adapter's fetch
- Modify: `app/services/pipeline.py:66-75`, `app/services/transcribe.py`, `app/services/openrouter.py:60-70,196-237`, `app/services/whisper_client.py` (accept a `Path`)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `stream_to_file` from Task 4 (2 GB cap).
- `fetch_audio(...) -> Path`. The caller owns the file and deletes it in a `finally` block.
- `transcribe_audio(session, audio_path: Path, ...)`. ffmpeg reads from the path directly, and the OpenRouter base64 step reads the *compressed* output file only.

- [ ] **Step 1: Write the failing test**: the pipeline passes a `Path`, the temp file is deleted after both success and failure, and the code no longer calls `BytesIO`
- [ ] **Step 2: Run it and confirm it fails**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run it and confirm it passes, then process one real long episode by hand and watch `docker stats`: memory should stay under 500 MB**
- [ ] **Step 5: Commit** (`perf: stream audio to disk instead of memory`)

---

### Task 14: Lighter clustering, bulk inserts, HTTP client reuse

**Files:**
- Modify: `app/services/clustering.py:55-91`
- Modify: `app/services/pipeline.py:128-151`
- Modify: `app/services/abs_poller.py`, `app/services/sync.py` (one adapter per `sync_all` run)
- Test: `tests/integration/test_clustering.py`

**Interfaces:**
- Clustering:
  - load only `id, transcript_id, embedding` (no `text`);
  - average the chunk embeddings per episode and cluster the episodes;
  - reduce to 50 dimensions with PCA (`sklearn.decomposition.PCA`; sklearn is already present because HDBSCAN comes from it — verify with `grep hdbscan pyproject.toml`, and add nothing if it isn't there) before HDBSCAN;
  - fetch the representative chunk texts only for the final clusters.
- Pipeline chunks are written with a single `insert(TranscriptChunk).values([...])`.

- [ ] **Step 1: Run `pytest tests/integration/test_clustering.py` before changing anything and record the results**
- [ ] **Step 2: Implement**
- [ ] **Step 3: Rerun the tests and confirm they pass; time `clusters/refresh` on the dev DB before and after, and write both numbers in the commit message**
- [ ] **Step 4: Commit** (`perf: per-episode PCA clustering, bulk chunk insert, shared HTTP clients`)

---

## Phase E: Features (each independent; do in any order)

### Task 15: Timestamp deep-links in the admin UI
- **Change:** in the admin `search.html`, semantic hits link to `/episodes/{id}?t={start_time}`. In `episode.html`, the player seeks to `t` on load, and every chunk gets a clickable timestamp. Copy the approach from `portal_episode.html:124-185`.
- **Test:** an integration test that the episode page renders with `?t=` and returns 200. Check the seeking in a browser by hand.
- **Commit:** `feat: timestamp deep links in admin`

### Task 16: Health panel
- **Change:** an admin card listing three things:
  - failing sources (from `/api/sync/status`);
  - episodes in `error` or `unavailable` status, with their reason;
  - "Retry" per episode and "Retry all transient", which call the existing `process` / `process-batch` endpoints.
- **Test:** `GET /api/episodes?status=error,unavailable` filter.
- **Commit:** `feat: health panel`

### Task 17: Notifications (ntfy / Home Assistant webhook)
- **Change:** create `app/services/notify.py` with `async notify(event: str, title: str, body: str) -> None`. It does nothing when the setting `notify_url` is empty. It POSTs JSON `{event, title, body}` to `notify_url`, or a plain-text body with a `Title` header if the URL host contains `ntfy`.
- **Events:**
  - `episode_ready` (opt-in setting `notify_on_ready`, default off);
  - `episode_failed_final`, when retries are exhausted;
  - `source_failing`, when `consecutive_failures` reaches 3.
- **Test:** pytest-httpx checks the payload for each event, and that nothing is sent when `notify_url` is empty.
- **Commit:** `feat: webhook/ntfy notifications`

### Task 18: Cost dashboard and monthly budget cap
- **Change:**
  - Embedding cost is included in `episode.cost`: `embed_batch`/`embed` returns `usage.cost` when present.
  - `GET /api/costs?months=6` returns totals per month, per podcast and per model.
  - Add a setting `monthly_budget_usd`; empty means no cap.
  - The queue refuses to start new episodes once the cost of episodes processed this month reaches the cap, and shows a banner in the admin.
- **Tests:** the aggregation query; at the cap, a new enqueue is held and the episode keeps status `new`.
- **Commit:** `feat: cost dashboard and budget cap`

### Task 19: Transcript export
- **Change:** `GET /api/episodes/{id}/export?format=txt|srt|vtt|md`. SRT and VTT are built from `timestamps_json` segments; they return 422 when there are no segments. `md` contains the title, summary and transcript. The button goes on the episode page.
- **Test:** each format, with a 2-segment fixture checked against exact expected output.
- **Commit:** `feat: transcript export`

### Task 20: Saved searches with alerts
- **Depends on:** Task 17 and the search-quality plan's `hybrid_search`.
- **Change:** create a table `saved_searches(id, query, mode, podcast_ids, created_at, last_notified_episode_ids JSONB)`. After an episode reaches `ready`, run each saved search limited to that episode. On a hit, `notify("saved_search_hit", …)`. CRUD lives in the admin.
- **Test:** an episode that matches triggers one notification; an episode that doesn't match triggers none.
- **Commit:** `feat: saved searches with alerts`

### Task 21: Queue priority ("process next")
- **Change:** `EpisodeQueue` uses `asyncio.PriorityQueue` with `(priority, seq, episode_id)`. A manual `POST /api/episodes/{id}/process` uses priority 0; bulk and poll enqueues use 10.
- **Test:** enqueue 5 bulk episodes, then 1 manual episode. The next item dequeued is the manual one.
- **Commit:** `feat: manual processing jumps the queue`

### Deferred
- **Speaker diarization:** effort L, local Whisper only, and heavy on CPU/GPU. Revisit if local Whisper becomes the main transcription path.
- **Moving inline Alpine code into `static/js`:** do it opportunistically when a template is touched. Task 3 starts it with `highlight.js`.
- **Claiming queue work in the DB with `SKIP LOCKED`:** only needed if the app ever runs more than one process. For now, add a comment in `app/main.py` saying "single process only: scheduler and queue are in-memory".

---

## Execution order

| Phase | Tasks | Why this order |
|---|---|---|
| A | 1 → 2 → 3 → 4 → 5 | Must be done before any portal is exposed externally |
| B | 9 → 6 → 7 → 8 | Task 9 first because Task 7 needs the settings service; this phase fixes the ABS-outage and sync problems |
| C | 10 → 11 → 12 | Data integrity, then restart safety, then remaining tests |
| D | 13 → 14 | Memory and speed |
| E | 15–21 | Pick by value; suggested order: 15, 16, 17, 18, 19, 21, 20 |
| – | Search-quality plan | After Phase B; its `get_embedding_config` builds on Task 9 |
