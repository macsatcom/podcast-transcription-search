"""Whole-database backup (pg_dump custom format) and restore (pg_restore, one transaction)."""

import asyncio
import logging
import os
import re
import uuid
from pathlib import Path
from urllib.parse import unquote, urlsplit

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text

from app.config import settings
from app.database import engine

logger = logging.getLogger(__name__)

CONFIRM_WORD = "RESTORE"
_lock = asyncio.Lock()


class BackupError(Exception):
    """A user-facing problem with a backup file or a restore request."""


def _conn_args() -> tuple[list[str], dict]:
    url = urlsplit(settings.database_url.replace("+asyncpg", ""))
    args = ["-h", url.hostname or "localhost", "-p", str(url.port or 5432), "-U", unquote(url.username or "")]
    env = {**os.environ, "PGPASSWORD": unquote(url.password or "")}
    return args, env


def _dbname() -> str:
    return unquote(urlsplit(settings.database_url).path.lstrip("/"))


def temp_path(suffix: str) -> Path:
    """A temp file in the data volume (large; the container's own /tmp may be small)."""
    directory = Path(settings.audio_temp_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"backup-{uuid.uuid4().hex}{suffix}"


async def _run(*cmd: str, env: dict) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {err.decode(errors='replace').strip()[-500:]}")
    return out.decode(errors="replace")


async def dump_to(path: Path) -> None:
    args, env = _conn_args()
    await _run("pg_dump", *args, "-Fc", "--no-owner", "-f", str(path), "-d", _dbname(), env=env)


def busy_reason() -> str | None:
    """Why a restore can't run right now, or None."""
    from app.services import reembed
    from app.services.queue_manager import episode_queue

    if episode_queue._currently_processing:
        return "an episode is being processed"
    if episode_queue._enqueued_ids:
        return "episodes are queued; clear the queue first"
    if reembed.is_running():
        return "a re-embed is running"
    return None


def _known_revisions() -> set[str]:
    script = ScriptDirectory.from_config(Config("alembic.ini"))
    return {rev.revision for rev in script.walk_revisions()}


async def _validate(path: Path) -> str:
    """Check the file is a backup of this app that this version can restore; return its revision."""
    _, env = _conn_args()
    try:
        listing = await _run("pg_restore", "--list", str(path), env=env)
    except RuntimeError as e:
        raise BackupError("This file is not a backup (pg_restore can't read it).") from e
    if not re.search(r"TABLE public episodes ", listing) or "alembic_version" not in listing:
        raise BackupError("This file is not a backup of this app (no episodes table).")
    data = await _run("pg_restore", "-a", "-t", "alembic_version", "-f", "-", str(path), env=env)
    match = re.search(r"COPY public\.alembic_version.*?;\n(.+?)\n\\\.", data, re.S)
    revision = match.group(1).strip() if match else ""
    if revision not in _known_revisions():
        raise BackupError(
            f"This backup is from a newer version of the app (schema {revision!r}); update the app first."
        )
    return revision


async def _terminate_other_sessions() -> None:
    await engine.dispose()
    async with engine.connect() as conn:
        await conn.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()"
            )
        )
        await conn.commit()
    await engine.dispose()


async def _upgrade_schema() -> None:
    from alembic import command

    await asyncio.to_thread(command.upgrade, Config("alembic.ini"), "head")


async def restore_from(path: Path) -> str:
    """Replace the whole database with the backup at `path`. Atomic: on failure nothing changes."""
    if _lock.locked():
        raise BackupError("A restore is already running.")
    async with _lock:
        revision = await _validate(path)
        if reason := busy_reason():
            raise BackupBusy(f"Can't restore while {reason}.")
        from app.main import scheduler
        from app.models.portal import Portal
        from app.portal_manager import portal_manager

        paused = scheduler.running
        if paused:
            scheduler.pause()
        await portal_manager.stop_all()
        try:
            await _terminate_other_sessions()
            args, env = _conn_args()
            await _run(
                "pg_restore",
                *args,
                "-d",
                _dbname(),
                "--clean",
                "--if-exists",
                "--no-owner",
                "--single-transaction",
                str(path),
                env=env,
            )
            await engine.dispose()
            await _upgrade_schema()
            logger.warning("Database restored from backup (schema %s)", revision)
        finally:
            await engine.dispose()
            from sqlalchemy import select

            from app.database import async_session

            async with async_session() as session:
                portals = (await session.execute(select(Portal))).scalars().all()
            await portal_manager.start_all(portals)
            if paused:
                scheduler.resume()
        return revision


class BackupBusy(BackupError):
    """Restore refused because work is running."""
