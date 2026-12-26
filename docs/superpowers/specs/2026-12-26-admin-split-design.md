# Admin split: Settings and Status

## Why

`/admin` is one long column of ten sections that mixes configuration (set
once) with things checked often (costs, health, re-embed progress). The
OpenRouter card alone holds the key, three models, embedding options,
reranking, the semantic threshold, concurrency, re-embed progress and the
Whisper URL. The user finds it a mess.

## Goals

- Two pages: **Settings** (`/admin`, configuration) and **Status**
  (`/admin/status`, usage, costs, health, progress).
- Both in the top navigation.
- The OpenRouter card split into smaller named groups.

## Non-goals

- No visual restyle, no new features, no API changes.

## Anti-goals

- Any setting or action that disappears or stops working.
- A re-embed whose progress can't be found.

## Layout (approved)

Settings (`/admin`):
1. OpenRouter: API key (Save & Load Models)
2. Models: transcription, summarization
3. Search: embedding model, dimensions, query prefix, rerank model and
   portal toggle, semantic threshold. Embedding change keeps the cost
   confirmation dialog. While a re-embed is not idle, one line links to
   Status.
4. Processing: max concurrent processing, self-hosted Whisper URL
5. Sources, Audiobookshelf, Notifications, Saved searches, Public portals,
   Authentication

Status (`/admin/status`):
1. Costs and monthly budget (the cap stays here, next to the spend)
2. Re-embed progress with Cancel / Resume / Finish cutover and its message
3. Health: failing sources, failed episodes
4. Data quality

## Approaches

- **Two server-rendered pages sharing one Alpine component** (chosen): split
  `admin.html` into `admin.html` and `admin_status.html`, keep the existing
  `adminView()` logic in a shared partial so nothing is rewritten. Lowest
  risk; every handler keeps working.
- Tabs on one page: still one long template, and the user asked for a split.
- Rewrite each page with its own component: cleaner long-term, but large and
  risky for a layout change.

## Left to the builder

Exact group headings and spacing; moving the "Save Model Choices" button so
each group saves the fields it shows (same PUT payload as today).
