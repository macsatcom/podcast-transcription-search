from unittest.mock import AsyncMock, MagicMock

from app import main
from app.services import reembed


async def test_startup_does_not_start_a_reembed(monkeypatch, tmp_path):
    # A recipe bump makes every chunk pending; the paid run must wait for an explicit trigger.
    started = []

    async def fake_loop(target_model):
        started.append(target_model)

    monkeypatch.setattr(reembed, "_reembed_loop", fake_loop)
    monkeypatch.setattr(reembed, "trigger_reembed", AsyncMock(side_effect=lambda m: started.append(m)))
    monkeypatch.setattr(main.settings, "portal_images_dir", str(tmp_path / "img"))
    monkeypatch.setattr(main.settings, "audio_temp_dir", str(tmp_path / "audio"))
    monkeypatch.setattr(main, "_run_alembic_upgrade", AsyncMock())
    monkeypatch.setattr(main, "episode_queue", MagicMock(start=AsyncMock(), stop=AsyncMock()))
    monkeypatch.setattr(main, "scheduler", MagicMock())
    monkeypatch.setattr(main, "portal_manager", MagicMock(start_all=AsyncMock(), stop_all=AsyncMock()))
    engine = MagicMock(dispose=AsyncMock())
    engine.begin.return_value.__aenter__ = AsyncMock()
    engine.begin.return_value.__aexit__ = AsyncMock(return_value=None)
    monkeypatch.setattr(main, "engine", engine)

    async with main.lifespan(main.app):
        pass

    assert started == []
