import asyncio
import logging
import time
import uuid
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from sqlalchemy import delete, insert, select

from app.adapters import RSSSourceAdapter
from app.adapters.abs import get_abs_adapter
from app.database import async_session
from app.models.cost_event import CostEvent
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.transcript import Transcript, TranscriptChunk
from app.services import notify, saved_searches
from app.services.embedder import (
    EMBEDDING_RECIPE,
    EmbeddingDimensionError,
    build_context_header,
    chunk_transcript,
    embed_chunks,
)
from app.services.setting_keys import DEFAULT_SUMMARIZATION_MODEL, SUMMARIZATION_MODEL
from app.services.settings_service import SettingsService
from app.services.summarize import generate_summary
from app.services.transcribe import transcribe_audio
from app.services.transcript_quality import detect_text_language, is_looping, loop_stats

logger = logging.getLogger(__name__)


class TranscriptRejected(Exception):
    """The transcript failed a quality check; retrying the same model would repeat it."""


# Structured JSON Lines event log — written to transcription_events.jsonl when
# log_dir is configured.  Pipeline code uses this logger for key lifecycle events
# so they are easy to grep/analyse in bulk.
event_logger = logging.getLogger("app.events.transcription")

# Delay before automatic retry N (1-based) of a transiently failed episode.
RETRY_DELAYS = (timedelta(minutes=10), timedelta(hours=1), timedelta(hours=6))
TRANSIENT_PREFIXES = ("download:", "http5xx:", "timeout:")

STAGE_TIMEOUTS = {
    "download": 900,
    "transcribe": 7200,  # 2 h — long BTB-style episodes (≥80 min) need time on slow hw
    "summarize": 300,
    "indexing": 600,
}


async def _run_with_timeout(coro, stage: str):
    timeout = STAGE_TIMEOUTS.get(stage, 300)
    return await asyncio.wait_for(coro, timeout=timeout)


def _transient_prefix(exc: Exception, stage: str) -> str | None:
    """Prefix for errors worth an automatic retry; None means permanent."""
    is_5xx = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
    if stage == "download":
        return "download:" if is_5xx or isinstance(exc, httpx.TransportError) else None
    if is_5xx or isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        # Connection failures never reached the provider, so they are as safe to retry as a 5xx.
        return "http5xx:"
    if isinstance(exc, httpx.ReadTimeout):
        return "timeout:"
    return None


def _describe(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{exc.request.url.host} returned {exc.response.status_code} {exc.response.reason_phrase}".strip()
    detail = str(exc)[:400]
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def mark_failed(episode: Episode, message: str, transient: bool) -> bool:
    """Set `error`, consume one attempt and schedule the next retry if budget remains.

    Returns True when this failure is final (no retry scheduled). Callers notify
    only after their commit succeeds.
    """
    episode.status = "error"
    episode.error_message = message[:500]
    episode.retry_count = (episode.retry_count or 0) + 1
    if transient and episode.retry_count <= len(RETRY_DELAYS):
        episode.next_retry_at = datetime.now(UTC) + RETRY_DELAYS[episode.retry_count - 1]
    else:
        episode.next_retry_at = None
        return True
    return False


def final_failure_notice(episode: Episode) -> tuple:
    """Capture the final-failure notification fields before commit expires the row."""
    return (episode.title, episode.podcast_id, episode.error_message)


def send_final_failure_notices(notices: list[tuple]) -> None:
    """Call only after the commit that recorded these failures has succeeded."""
    for title, podcast_id, error in notices:
        notify.spawn(notify.episode_failed_final(title, podcast_id, error))


def _add_cost(session, episode: Episode, stage: str, model: str | None, amount: float) -> None:
    """Record a paid stage in the cost ledger; callers commit at once so failed runs still count.

    episode.cost is a display total only; spend and the budget cap read cost_events.
    """
    if amount:
        episode.cost = round((episode.cost or 0) + amount, 6)
        episode.cost_at = datetime.now(UTC)
        session.add(
            CostEvent(episode_id=episode.id, podcast_id=episode.podcast_id, stage=stage, model=model, amount=amount)
        )


async def _summarization_model(session) -> str:
    return await SettingsService(session).get_str(SUMMARIZATION_MODEL, DEFAULT_SUMMARIZATION_MODEL)


async def _record_failure(session, episode_id, message: str, transient: bool) -> None:
    try:
        await session.rollback()
        episode = await session.get(Episode, episode_id)
        if not episode:
            return
        notices = [final_failure_notice(episode)] if mark_failed(episode, message, transient) else []
        await session.commit()
        send_final_failure_notices(notices)
    except Exception:
        logger.exception("EPISODE %s: could not record failure", episode_id)


async def process_episode(episode_id):
    t0 = time.monotonic()
    # Capture which stage we were in when (if) the failure occurred. The DB
    # row may already have moved past it after a rollback, so we track it here.
    current_stage: str = "queued"
    audio_path: Path | None = None

    async with async_session() as session, AsyncExitStack() as stack:
        episode = await session.get(Episode, episode_id)
        if not episode:
            return
        if episode.status == "ready":
            return

        try:
            current_stage = "download"
            episode.status = "downloading"
            episode.error_message = None
            await session.commit()

            if getattr(episode, "abs_item_id", None):
                adapter = await get_abs_adapter(session)
                stack.push_async_callback(adapter.close)
                fetch = adapter.fetch_audio(
                    episode.audio_url, abs_item_id=episode.abs_item_id, abs_episode_id=episode.abs_episode_id
                )
            else:
                fetch = RSSSourceAdapter().fetch_audio(episode.audio_url)
            audio_path = await _run_with_timeout(fetch, "download")
            t1 = time.monotonic()
            logger.info("EPISODE %s: download took %.0fs", episode_id, t1 - t0)

            current_stage = "transcribe"
            episode.status = "transcribing"
            await session.commit()

            full_text, segments, model_used, transcribe_cost = await _run_with_timeout(
                transcribe_audio(session, audio_path), "transcribe"
            )
            # Guard: some whisper providers return null for text; treat as empty string.
            full_text = full_text or ""
            _add_cost(session, episode, "transcribe", model_used, transcribe_cost)
            await session.commit()
            t2 = time.monotonic()
            logger.info("EPISODE %s: transcribe took %.0fs", episode_id, t2 - t1)

            if is_looping(full_text):
                share, repeats = loop_stats(full_text)
                raise TranscriptRejected(
                    f"Transcript rejected: repetition loop in {share:.0%} of the text "
                    f"(one phrase repeated {repeats}x) from {model_used}"
                )
            language = detect_text_language(full_text)

            result = await session.execute(select(Transcript).where(Transcript.episode_id == episode.id))
            existing = result.scalar_one_or_none()
            if existing:
                await session.execute(delete(TranscriptChunk).where(TranscriptChunk.transcript_id == existing.id))
                await session.delete(existing)
                await session.flush()

            transcript = Transcript(
                episode_id=episode.id,
                full_text=full_text,
                detected_language=language,
                timestamps_json=segments,
            )
            session.add(transcript)
            await session.commit()

            current_stage = "summarize"
            episode.status = "summarizing"
            await session.commit()

            summary_model = await _summarization_model(session)
            summary, summarize_cost = await _run_with_timeout(
                generate_summary(session, full_text, language), "summarize"
            )
            _add_cost(session, episode, "summarize", summary_model, summarize_cost)
            await session.commit()
            transcript = await session.get(Transcript, transcript.id)
            if transcript:
                transcript.summary = summary
                await session.commit()
            t3 = time.monotonic()
            logger.info("EPISODE %s: summarize took %.0fs", episode_id, t3 - t2)

            current_stage = "indexing"
            episode.status = "indexing"
            await session.commit()

            chunks = chunk_transcript(full_text, segments)
            chunk_texts = [c.text for c in chunks]
            podcast = await session.get(Podcast, episode.podcast_id)
            header = build_context_header(podcast.title if podcast else None, episode.title, summary)
            try:
                model_used_embed, embeddings, embed_cost = await _run_with_timeout(
                    embed_chunks(session, chunk_texts, header=header), "indexing"
                )
            except EmbeddingDimensionError as exc:
                # Paid for but unusable: keep the ledger row, insert nothing.
                _add_cost(session, episode, "embed", exc.model, exc.cost)
                await session.commit()
                raise
            _add_cost(session, episode, "embed", model_used_embed, embed_cost)
            await session.commit()
            embedding_dim = len(embeddings[0]) if embeddings else None

            rows = [
                {
                    "id": uuid.uuid4(),
                    "transcript_id": transcript.id,
                    "chunk_index": i,
                    "text": chunk.text,
                    "embedding": embedding,
                    "embedding_model": model_used_embed,
                    "embedding_dim": embedding_dim,
                    "embedding_recipe": EMBEDDING_RECIPE,
                    "start_time": chunk.start_time,
                    "end_time": chunk.end_time,
                }
                for i, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=False))
            ]
            if rows:
                await session.execute(insert(TranscriptChunk), rows)

            total = time.monotonic() - t0
            episode.model_used = model_used
            episode.processing_seconds = int(total)
            episode.status = "ready"
            episode.retry_count = 0
            episode.next_retry_at = None
            episode.queue_hold_at = None
            await session.commit()
            logger.info("EPISODE %s: total %.0fs \u2014 ready", episode_id, total)
            notify.spawn(notify.episode_ready(episode.title, episode.podcast_id))
            saved_searches.schedule_check(episode.id)
            event_logger.info(
                "episode_complete",
                extra={
                    "event": "episode_complete",
                    "episode_id": str(episode_id),
                    "elapsed_s": int(total),
                    "model": model_used,
                    "cost": episode.cost,
                    "char_count": len(full_text),
                },
            )

        except TimeoutError:
            elapsed = time.monotonic() - t0
            stage_at_failure = current_stage
            logger.warning(
                "EPISODE %s: timed out in stage '%s' after %.0fs",
                episode_id,
                stage_at_failure,
                elapsed,
            )
            event_logger.error(
                "episode_timeout",
                extra={
                    "event": "episode_timeout",
                    "episode_id": str(episode_id),
                    "stage": stage_at_failure,
                    "elapsed_s": int(elapsed),
                },
            )
            await _record_failure(
                session,
                episode_id,
                f"timeout: timed out after {int(elapsed)}s in stage: {stage_at_failure}",
                transient=True,
            )

        except Exception as e:
            elapsed = time.monotonic() - t0
            stage_at_failure = current_stage
            logger.exception(
                "EPISODE %s: failed in stage '%s' after %.0fs: %s",
                episode_id,
                stage_at_failure,
                elapsed,
                e,
            )
            event_logger.error(
                "episode_failed",
                extra={
                    "event": "episode_failed",
                    "episode_id": str(episode_id),
                    "stage": stage_at_failure,
                    "elapsed_s": int(elapsed),
                    "error": str(e)[:480],
                },
            )
            prefix = _transient_prefix(e, stage_at_failure)
            if prefix:
                message = f"{prefix} {_describe(e)}"
            else:
                message = f"[{stage_at_failure}] {str(e)[:480]}"
            await _record_failure(session, episode_id, message, transient=prefix is not None)
        finally:
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)
