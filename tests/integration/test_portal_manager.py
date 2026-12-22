import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.portal_manager import PortalManager


def _proc():
    proc = MagicMock(returncode=None)
    proc.stdout = MagicMock()
    proc.stdout.__aiter__.return_value = []
    proc.stderr = MagicMock()
    proc.stderr.__aiter__.return_value = []
    exited = asyncio.Event()

    async def wait():
        await exited.wait()
        return proc.returncode

    def send_signal(sig):
        proc.returncode = -sig
        exited.set()

    proc.wait = AsyncMock(side_effect=wait)
    proc.send_signal = MagicMock(side_effect=send_signal)
    return proc


async def test_start_then_stop_updates_running_state():
    manager = PortalManager()
    portal = SimpleNamespace(id="p1", port=9201)
    proc = _proc()
    with patch("app.portal_manager.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)) as spawn:
        assert not manager.is_running("p1")
        await manager.start(portal)
        assert manager.is_running("p1")

        await manager.start(portal)
        assert spawn.await_count == 1

        await manager.stop("p1")

    proc.send_signal.assert_called_once_with(signal.SIGTERM)
    assert not manager.is_running("p1")
    assert "p1" not in manager._processes


async def test_stop_kills_process_that_ignores_sigterm():
    manager = PortalManager()
    proc = MagicMock(returncode=None)
    proc.send_signal = MagicMock()
    proc.wait = AsyncMock(return_value=-9)
    manager._processes["p1"] = proc

    async def timeout(coro, timeout):
        coro.close()
        raise TimeoutError

    with patch("app.portal_manager.asyncio.wait_for", new=timeout):
        await manager.stop("p1")

    proc.kill.assert_called_once()
    assert not manager.is_running("p1")


async def test_stop_unknown_portal_is_noop():
    manager = PortalManager()
    await manager.stop("missing")
    assert not manager.is_running("missing")
    assert manager._processes == {}
