"""Backup download and restore against the real test database (needs pg_dump/pg_restore 16)."""

import shutil
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings
from app.main import app
from app.services import backup

pytestmark = pytest.mark.skipif(shutil.which("pg_dump") is None, reason="needs PostgreSQL 16 client tools")


@pytest.fixture
async def api(test_engine):
    # Own client: restore terminates every session, so nothing may share the test's db_session.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def _sql(query: str, **params):
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.begin() as conn:
            result = await conn.execute(text(query), params)
            return result.all() if result.returns_rows else None
    finally:
        await engine.dispose()


async def _add_podcast(title: str) -> str:
    pid = str(uuid.uuid4())
    await _sql("INSERT INTO podcasts (id, title, auto_process) VALUES (:id, :t, false)", id=pid, t=title)
    return pid


async def _titles() -> set[str]:
    return {r[0] for r in await _sql("SELECT title FROM podcasts WHERE title LIKE 'backup-test-%'")}


async def _download(api) -> bytes:
    r = await api.get("/api/backup/download")
    assert r.status_code == 200, r.text
    assert "podcast-backup-" in r.headers["content-disposition"]
    assert r.content[:5] == b"PGDMP"  # pg_dump custom format
    return r.content


async def _restore(api, content: bytes, confirm: str = "RESTORE"):
    return await api.post(
        "/api/backup/restore",
        data={"confirm": confirm},
        files={"file": ("backup.dump", content, "application/octet-stream")},
    )


async def test_backup_roundtrip_restores_the_earlier_state(api):
    await _add_podcast("backup-test-before")
    dump = await _download(api)
    await _add_podcast("backup-test-after")

    r = await _restore(api, dump)

    assert r.status_code == 200, r.text
    assert await _titles() == {"backup-test-before"}
    # The app keeps working on fresh connections after the restore.
    assert (await api.get("/api/podcasts")).status_code == 200
    await _sql("DELETE FROM podcasts WHERE title LIKE 'backup-test-%'")


async def test_restore_requires_typed_confirmation(api):
    dump = await _download(api)
    await _add_podcast("backup-test-kept")

    r = await _restore(api, dump, confirm="yes")

    assert r.status_code == 400
    assert "backup-test-kept" in await _titles()
    await _sql("DELETE FROM podcasts WHERE title LIKE 'backup-test-%'")


async def test_restore_rejects_a_file_that_is_not_a_backup(api):
    await _add_podcast("backup-test-kept")

    r = await _restore(api, b"this is not a database backup")

    assert r.status_code == 400 and "not a backup" in r.json()["detail"]
    assert "backup-test-kept" in await _titles()
    await _sql("DELETE FROM podcasts WHERE title LIKE 'backup-test-%'")


async def test_restore_rejects_a_backup_from_a_newer_app(api):
    (current,) = (await _sql("SELECT version_num FROM alembic_version"))[0]
    await _sql("UPDATE alembic_version SET version_num = '9999_from_the_future'")
    try:
        dump = await _download(api)
    finally:
        await _sql("UPDATE alembic_version SET version_num = :v", v=current)

    r = await _restore(api, dump)

    assert r.status_code == 400 and "newer" in r.json()["detail"]
    assert (await _sql("SELECT version_num FROM alembic_version"))[0][0] == current


async def test_restore_refused_while_work_is_running(api, monkeypatch):
    dump = await _download(api)
    monkeypatch.setattr(backup, "busy_reason", lambda: "an episode is being processed")

    r = await _restore(api, dump)

    assert r.status_code == 409 and "being processed" in r.json()["detail"]


async def test_settings_page_has_backup_card(api):
    r = await api.get("/admin")
    assert "/api/backup/download" in r.text and "restoreBackup()" in r.text
