# Admin Split (Settings / Status) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split `/admin` into Settings (`/admin`) and Status (`/admin/status`), and break the OpenRouter card into Models / Search / Processing groups.

**Architecture:** Move the inline admin JS unchanged into `app/static/js/admin.js` so both pages share `adminView()` and the panel components. `admin.html` keeps configuration; new `admin_status.html` gets Costs, Re-embed progress, Health and Data quality, plus the re-embed confirm dialog (Resume opens it).

**Tech Stack:** FastAPI + Jinja2 templates, Alpine.js, pytest + httpx.

**Spec:** `docs/superpowers/specs/2026-12-26-admin-split-design.md`

## Global Constraints

- No API changes; every existing control keeps its handler and payload.
- Auth is global (`app/auth.py` PUBLIC_PATHS), so `/admin/status` is protected without changes.

## Review Focus

- Resume / Re-embed now on Status must still open the cost confirmation dialog — test: Status page contains `confirmReembed()`.
- A re-embed error message must be visible on Status — test: page contains `reembed.message`.
- Settings must point to Status while a re-embed is not idle — test: Settings contains a link to `/admin/status`.
- Both pages load the shared script — test: both contain `/static/js/admin.js`.
- Nav marks the right item active on `/admin/status` (manual check in the browser).

---

### Task 1: Status page, shared script, Settings regrouped

**Files:**
- Create: `app/static/js/admin.js` (the `<script>` block of `admin.html` moved verbatim, plus `adminView().loadStatus()`)
- Create: `app/templates/admin_status.html`
- Modify: `app/templates/admin.html`, `app/routers/ui.py`, `app/templates/base.html`
- Test: `tests/integration/test_admin_pages.py`

**Interfaces:**
- Produces: `GET /admin/status` (HTML, template `admin_status.html`); `adminView().loadStatus()` = `refreshReembedStatus()` + `loadQualityStats()`.

- [ ] **Step 1: Write the failing tests** — `test_status_page_has_usage_sections` (GET `/admin/status` is 200 and contains `costsPanel()`, `healthPanel()`, `loadQualityStats`/`qualityStats`, `reembed.message`, `confirmReembed()`, `/static/js/admin.js`); `test_settings_page_has_no_usage_sections` (GET `/admin` is 200, contains `saveModels()` and `href="/admin/status"`, and does not contain `costsPanel()`, `healthPanel()`, `qualityStats`); `test_nav_has_settings_and_status` (GET `/` contains `href="/admin/status"`).
- [ ] **Step 2: Run** `pytest tests/integration/test_admin_pages.py -v` — expect FAIL (404 for `/admin/status`).
- [ ] **Step 3: Implement.** Move JS; build `admin_status.html` (Costs, Embedding cutover panel, Health, Data quality, confirm dialog; `x-init="loadStatus()"`); in `admin.html` remove those cards, split the OpenRouter card into "OpenRouter" (key), "Models" (transcription, summarization), "Search" (embedding model/dims/prefix, rerank, threshold), "Processing" (concurrency, Whisper URL) with one Save Model Choices button at the end, and a one-line "Re-embed <status> · <progress> — see Status" link when status is not idle; route in `ui.py`; nav: rename "Admin" to "Settings", add "Status" (`nav-status`, active on `/admin/status`, Settings active on other `/admin` paths). Replace "Check server logs, then resume." with "See the message below, then resume."
- [ ] **Step 4: Run** the new tests and the full suite — expect PASS.
- [ ] **Step 5: Commit** `feat: split admin into Settings and Status pages`.
