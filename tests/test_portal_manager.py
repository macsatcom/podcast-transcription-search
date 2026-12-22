from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import settings
from app.portal_manager import PortalManager


async def _start_args(monkeypatch, trust):
    monkeypatch.setattr(settings, "trust_proxy_headers", trust)
    proc = MagicMock(returncode=None)
    with (
        patch("app.portal_manager.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as spawn,
        patch("app.portal_manager.asyncio.create_task", side_effect=lambda coro: coro.close()),
    ):
        await PortalManager().start(SimpleNamespace(id="p1", port=9200))
    return list(spawn.call_args.args)


@pytest.mark.asyncio
async def test_portal_started_with_proxy_headers_when_trusted(monkeypatch):
    args = await _start_args(monkeypatch, True)
    assert args[-3:] == ["--proxy-headers", "--forwarded-allow-ips", "*"]


@pytest.mark.asyncio
async def test_portal_started_without_proxy_headers_by_default(monkeypatch):
    args = await _start_args(monkeypatch, False)
    assert "--proxy-headers" not in args


@pytest.mark.asyncio
async def test_old_watcher_does_not_untrack_restarted_portal():
    manager = PortalManager()
    old, new = MagicMock(returncode=0), MagicMock(returncode=None)
    old.wait = AsyncMock(return_value=0)
    manager._processes["p1"] = new
    await manager._watch("p1", old)
    assert manager._processes["p1"] is new
