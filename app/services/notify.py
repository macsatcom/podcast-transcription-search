"""Outbound notifications to an ntfy topic or a Home Assistant webhook.

`notify_url` is admin-configured and LAN targets (e.g. Home Assistant) are the
whole point, so the public-URL SSRF guard is deliberately NOT applied here.
The URL may embed a webhook id or token: never log it.
"""

import asyncio
import logging
import unicodedata
import uuid
from collections.abc import Coroutine
from urllib.parse import urlsplit

import httpx

from app.database import async_session
from app.models.podcast import Podcast
from app.services.setting_keys import NOTIFY_ON_READY, NOTIFY_URL
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 5.0

_tasks: set[asyncio.Task] = set()


def _header_safe(value: str) -> str:
    """Single-line, ASCII-only header value (ntfy Title)."""
    one_line = " ".join(value.split())
    ascii_only = unicodedata.normalize("NFKD", one_line).encode("ascii", "ignore").decode("ascii")
    return ascii_only[:200]


def describe_error(e: Exception) -> str:
    """Exception summary that never includes the (secret) URL."""
    response = getattr(e, "response", None) if isinstance(e, httpx.HTTPStatusError) else None
    if response is not None:
        return f"{type(e).__name__} (HTTP {response.status_code})"
    return type(e).__name__


def _join(prefix: str, text: str) -> str:
    return f"{prefix}: {text}" if prefix else text


async def _get_url() -> str:
    async with async_session() as session:
        return (await SettingsService(session).get_str(NOTIFY_URL)).strip()


async def is_configured() -> bool:
    return bool(await _get_url())


async def send(url: str, event: str, title: str, body: str) -> None:
    """POST one notification to `url`. Raises on transport/HTTP errors."""
    host = (urlsplit(url).hostname or "").lower()
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        if "ntfy" in host:
            resp = await client.post(
                url,
                content=body.encode("utf-8"),
                headers={"Title": _header_safe(title), "Content-Type": "text/plain; charset=utf-8"},
            )
        else:
            resp = await client.post(url, json={"event": event, "title": title, "body": body})
        resp.raise_for_status()


async def notify(event: str, title: str, body: str) -> None:
    """Send a notification if `notify_url` is set. Never raises."""
    try:
        url = await _get_url()
        if not url:
            return
        await send(url, event, title, body)
    except Exception as e:
        logger.warning("Notification %s failed: %s", event, describe_error(e))


async def drain(timeout: float) -> None:
    """Wait (bounded) for in-flight notifications, e.g. at shutdown."""
    if _tasks:
        await asyncio.wait(set(_tasks), timeout=timeout)


def spawn(coro: Coroutine) -> None:
    """Fire-and-forget a notification coroutine without blocking the caller."""
    try:
        task = asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        coro.close()
        return
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def _podcast_title(podcast_id: uuid.UUID | None) -> str:
    if podcast_id is None:
        return ""
    async with async_session() as session:
        podcast = await session.get(Podcast, podcast_id)
        return podcast.title if podcast else ""


async def episode_ready(episode_title: str, podcast_id: uuid.UUID | None) -> None:
    try:
        async with async_session() as session:
            svc = SettingsService(session)
            if (await svc.get_str(NOTIFY_ON_READY)).lower() not in ("1", "true", "on", "yes"):
                return
            if not (await svc.get_str(NOTIFY_URL)).strip():
                return
        podcast = await _podcast_title(podcast_id)
        await notify("episode_ready", f"Episode ready: {episode_title}", _join(podcast, episode_title))
    except Exception as e:
        logger.warning("Notification episode_ready failed: %s", describe_error(e))


async def episode_failed_final(episode_title: str, podcast_id: uuid.UUID | None, error: str) -> None:
    try:
        if not await _get_url():
            return
        podcast = await _podcast_title(podcast_id)
        await notify(
            "episode_failed_final",
            f"Episode failed: {episode_title}",
            f"{_join(podcast, episode_title)}\n{error}",
        )
    except Exception as e:
        logger.warning("Notification episode_failed_final failed: %s", describe_error(e))


async def source_failing(podcast_id: uuid.UUID | None, failures: int, error: str | None) -> None:
    try:
        if not await _get_url():
            return
        podcast = await _podcast_title(podcast_id)
        await notify(
            "source_failing",
            _join("Source failing", podcast or "unknown podcast"),
            f"{failures} consecutive sync failures. Last error: {error or 'unknown'}",
        )
    except Exception as e:
        logger.warning("Notification source_failing failed: %s", describe_error(e))
