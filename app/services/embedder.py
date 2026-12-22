"""Chunking + embedding for transcripts.

Chunks are aligned to whisper segment timestamps when available so the search
UI can deep-link into the audio at the moment a hit appears. When segments
are missing (legacy transcripts, transcription provider that didn't return
them), we fall back to word-based chunking with `start_time` / `end_time`
left as `None`.

Targets:
- ~250 words per chunk (down from 500). Smaller chunks give the embedding
  model less surface area to dilute, which materially improves cosine
  similarity for narrow factual queries.
- ~40-word overlap (down from 50, scaled to the smaller chunk size). Keeps
  context across chunk boundaries without too much duplication.
"""

import logging
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.setting_keys import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_QUERY_PREFIX,
    LEGACY_EMBEDDING_DIMENSIONS,
)
from app.services.settings_service import SettingsService, get_embedding_model

logger = logging.getLogger(__name__)

CHUNK_SIZE = 250
CHUNK_OVERLAP = 40

# Max texts per embeddings request; keeps payloads well under provider limits.
# 64 (not the plan's 32): already in production, and ~250-word chunks plus a
# ~100-word header stay far below provider request limits.
EMBED_BATCH_SIZE = 64

CONTEXT_SUMMARY_CHARS = 400
# Identifies the text that was embedded (header format). Bump on any header
# change: chunks with another recipe become pending for re-embed.
EMBEDDING_RECIPE = "ctx1"


def _one_line(value: str | None) -> str:
    return " ".join(str(value).split()) if value else ""


def build_context_header(podcast_title: str | None, episode_title: str | None, summary: str | None) -> str:
    """Context prepended to each chunk before embedding (never stored or rendered)."""
    lines = []
    if podcast := _one_line(podcast_title):
        lines.append(f"Podcast: {podcast}")
    if episode := _one_line(episode_title):
        lines.append(f"Episode: {episode}")
    if text := _one_line(summary):
        if len(text) > CONTEXT_SUMMARY_CHARS:
            cut = text[:CONTEXT_SUMMARY_CHARS]
            space = cut.rfind(" ")
            text = (cut[:space] if space > 0 else cut).rstrip() + "…"
        lines.append(f"Summary: {text}")
    return "\n".join(lines) + "\n\n" if lines else ""


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    dimensions: int
    query_prefix: str
    # Whether `dimensions` was configured explicitly (vs. the model default).
    explicit_dimensions: bool = False

    @property
    def request_dimensions(self) -> int | None:
        """Value for the `dimensions` request param, or None to omit it.

        The legacy model's existing vectors were made without the param, so we
        only send it for that model when an admin set it explicitly.
        """
        if self.model == DEFAULT_EMBEDDING_MODEL and not self.explicit_dimensions:
            return None
        return self.dimensions


def default_dimensions(model: str) -> int:
    """The dimension used when `embedding_dimensions` is empty."""
    return LEGACY_EMBEDDING_DIMENSIONS if model == DEFAULT_EMBEDDING_MODEL else DEFAULT_EMBEDDING_DIMENSIONS


async def get_embedding_config(session: AsyncSession) -> EmbeddingConfig:
    """Resolve model, dimensions and query prefix from settings."""
    svc = SettingsService(session)
    model = await get_embedding_model(session)
    default_dims = default_dimensions(model)
    explicit = bool(await svc.get_str(EMBEDDING_DIMENSIONS))
    dimensions = await svc.get_int(EMBEDDING_DIMENSIONS, default_dims)
    prefix = await svc.get_str(EMBEDDING_QUERY_PREFIX)
    return EmbeddingConfig(model=model, dimensions=dimensions, query_prefix=prefix, explicit_dimensions=explicit)


@dataclass
class TextChunk:
    """One indexable chunk with optional audio-time alignment."""

    text: str
    start_time: float | None = None
    end_time: float | None = None


def _segment_words(seg: dict) -> list[str]:
    return seg.get("text", "").strip().split()


def chunk_segments(
    segments: list[dict] | None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Build word-aligned chunks from whisper segments.

    Each chunk is a contiguous run of segments accumulating to ~chunk_size
    words. The next chunk starts `overlap` words back from the end of the
    previous one (rounded to segment boundaries — we never split a segment).
    """
    if not segments:
        return []

    seg_words = [_segment_words(seg) for seg in segments]
    n = len(segments)

    chunks: list[TextChunk] = []
    i = 0
    while i < n:
        word_count = 0
        j = i
        while j < n and word_count < chunk_size:
            word_count += len(seg_words[j])
            j += 1

        chunk_segs = segments[i:j]
        text = " ".join(seg.get("text", "").strip() for seg in chunk_segs).strip()
        if text:
            start_time = chunk_segs[0].get("start")
            end_time = chunk_segs[-1].get("end")
            chunks.append(
                TextChunk(
                    text=text,
                    start_time=float(start_time) if start_time is not None else None,
                    end_time=float(end_time) if end_time is not None else None,
                )
            )

        if j >= n:
            break

        # Walk back from j until we've covered `overlap` words. Always step
        # forward at least one segment from `i` to guarantee progress.
        overlap_words = 0
        k = j
        while k > i + 1 and overlap_words < overlap:
            k -= 1
            overlap_words += len(seg_words[k])
        i = k

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Word-based fallback chunker (no timestamps).

    Used when whisper segments aren't available — produces TextChunk objects
    with start_time / end_time set to None so the rest of the pipeline can
    handle aligned and unaligned chunks uniformly.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[TextChunk] = []
    start = 0
    n = len(words)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(TextChunk(text=" ".join(words[start:end])))
        if end >= n:
            break
        start = end - overlap

    return chunks


def chunk_transcript(
    full_text: str,
    segments: list[dict] | None,
) -> list[TextChunk]:
    """Pick the best chunker for what's available.

    Prefer segment-aligned chunks (with timestamps); fall back to word-based
    chunking on the joined full_text when segments are missing or empty.
    """
    aligned = chunk_segments(segments)
    if aligned:
        return aligned
    return chunk_text(full_text)


class EmbeddingDimensionError(ValueError):
    """Vectors came back at the wrong length. Carries the cost already spent."""

    def __init__(self, message: str, model: str, cost: float):
        super().__init__(message)
        self.model = model
        self.cost = cost


async def embed_chunks(
    session,
    chunks: list[str],
    header: str = "",
    model: str | None = None,
) -> tuple[str, list[list[float]], float]:
    """Embed a list of chunk texts (documents: no query prefix), each prefixed with ``header``.

    Returns ``(model_used, embeddings, cost)``. The model is read from the
    `embedding_model` Setting unless overridden, and is returned alongside
    the vectors so the caller can persist it on each chunk row — searcher
    filters by `embedding_model` to avoid cross-model space drift.
    """
    config = await get_embedding_config(session)
    resolved_model = model or config.model
    dimensions = config.request_dimensions if resolved_model == config.model else None
    api_key = await get_api_key(session)

    embeddings: list[list[float]] = []
    cost = 0.0
    async with OpenRouterClient(api_key=api_key) as client:
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            vectors, batch_cost = await client.embed_batch_with_cost(
                resolved_model, [header + c for c in chunks[start : start + EMBED_BATCH_SIZE]], dimensions
            )
            embeddings.extend(vectors)
            cost += batch_cost
    if resolved_model == config.model:
        wrong = {len(v) for v in embeddings} - {config.dimensions}
        if wrong:
            raise EmbeddingDimensionError(
                f"{resolved_model} returned {sorted(wrong)}-dim embeddings, expected {config.dimensions}",
                resolved_model,
                cost,
            )
    return resolved_model, embeddings, cost
