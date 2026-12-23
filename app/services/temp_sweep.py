import logging
import os
import tempfile
import time

from app.config import settings
from app.services.pipeline import STAGE_TIMEOUTS

logger = logging.getLogger(__name__)

# Anything older than a full pipeline run plus slack is an orphan (e.g. ffmpeg
# outliving a stage timeout, or a hard crash that skipped every finally).
MAX_TEMP_AGE_SECONDS = sum(STAGE_TIMEOUTS.values()) + 600


def _usable_dir(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return False
    return os.access(path, os.W_OK | os.X_OK)


def ensure_audio_temp_dir() -> str:
    """Make settings.audio_temp_dir point at a writable directory and return it.

    A bind-mounted directory is often owned by root while the app runs as a
    non-root user; rather than failing every download, fall back to a private
    directory under the system temp dir.
    """
    configured = settings.audio_temp_dir
    if _usable_dir(configured):
        return configured
    fallback = os.path.join(tempfile.gettempdir(), "podcast-audio")
    if not _usable_dir(fallback):
        raise RuntimeError(f"No writable audio temp dir: {configured!r} and {fallback!r} both failed")
    logger.warning("audio_temp_dir %r is not writable by this user; using %r instead", configured, fallback)
    settings.audio_temp_dir = fallback
    return fallback


def sweep_audio_temp(max_age_seconds: float | None = None) -> tuple[int, int]:
    """Delete regular files directly inside audio_temp_dir.

    With max_age_seconds=None every file goes (startup, before the queue runs);
    otherwise only files whose mtime is older than that. Never recurses, never
    follows symlinks, never removes the directory itself.
    """
    root = settings.audio_temp_dir
    if not root or os.path.realpath(root) == "/":
        logger.warning("Refusing to sweep unsafe audio_temp_dir %r", root)
        return 0, 0
    cutoff = None if max_age_seconds is None else time.time() - max_age_seconds
    files = size = 0
    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return 0, 0
    for entry in entries:
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            st = entry.stat(follow_symlinks=False)
            if cutoff is not None and st.st_mtime >= cutoff:
                continue
            os.unlink(entry.path)
        except OSError:
            logger.warning("Could not remove temp file %s", entry.path, exc_info=True)
            continue
        files += 1
        size += st.st_size
    if files:
        logger.info("Audio temp sweep removed %d files (%d bytes) from %s", files, size, root)
    return files, size


async def sweep_stale_audio_temp() -> None:
    import asyncio

    await asyncio.to_thread(sweep_audio_temp, MAX_TEMP_AGE_SECONDS)
