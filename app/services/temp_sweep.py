import logging
import os
import time

from app.config import settings
from app.services.pipeline import STAGE_TIMEOUTS

logger = logging.getLogger(__name__)

# Anything older than a full pipeline run plus slack is an orphan (e.g. ffmpeg
# outliving a stage timeout, or a hard crash that skipped every finally).
MAX_TEMP_AGE_SECONDS = sum(STAGE_TIMEOUTS.values()) + 600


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
