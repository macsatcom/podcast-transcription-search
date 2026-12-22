import logging

import pytest
from sqlalchemy import delete

from app.config import settings as env_settings
from app.models.setting import Setting
from app.services import settings_service
from app.services.setting_keys import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL
from app.services.settings_service import SettingsService, get_embedding_model

KEY = "openrouter_api_key"


@pytest.fixture
async def clean(db_session):
    keys = [KEY, "some_int", "some_float", EMBEDDING_MODEL, "unknown_key"]
    await db_session.execute(delete(Setting).where(Setting.key.in_(keys)))
    await db_session.commit()
    yield db_session
    await db_session.rollback()
    await db_session.execute(delete(Setting).where(Setting.key.in_(keys)))
    await db_session.commit()


async def test_db_value_wins_over_env(clean, monkeypatch):
    monkeypatch.setattr(env_settings, KEY, "env-key")
    svc = SettingsService(clean)
    await svc.set(KEY, "db-key")
    assert await svc.get_str(KEY) == "db-key"


async def test_empty_db_value_falls_back_to_env(clean, monkeypatch):
    monkeypatch.setattr(env_settings, KEY, "env-key")
    svc = SettingsService(clean)
    await svc.set(KEY, "")
    assert await svc.get_str(KEY, "dflt") == "env-key"


async def test_empty_db_and_env_falls_back_to_default(clean, monkeypatch):
    monkeypatch.setattr(env_settings, KEY, "")
    svc = SettingsService(clean)
    await svc.set(KEY, "")
    assert await svc.get_str(KEY, "dflt") == "dflt"
    assert await svc.get_str("unknown_key", "x") == "x"


async def test_bad_int_returns_default_and_warns(clean, caplog, monkeypatch):
    # alembic's fileConfig (run by the test DB fixture) disables pre-existing loggers.
    monkeypatch.setattr(settings_service.logger, "disabled", False)
    svc = SettingsService(clean)
    await svc.set("some_int", "abc")
    with caplog.at_level(logging.WARNING):
        assert await svc.get_int("some_int", 7) == 7
    assert "some_int" in caplog.text
    await svc.set("some_int", "12")
    assert await svc.get_int("some_int", 7) == 12


async def test_bad_float_returns_default(clean):
    svc = SettingsService(clean)
    await svc.set("some_float", "nope")
    assert await svc.get_float("some_float", 0.5) == 0.5
    await svc.set("some_float", "0.25")
    assert await svc.get_float("some_float", 0.5) == 0.25


async def test_get_embedding_model_empty_means_default(clean):
    svc = SettingsService(clean)
    assert await get_embedding_model(clean) == DEFAULT_EMBEDDING_MODEL
    await svc.set(EMBEDDING_MODEL, "")
    assert await get_embedding_model(clean) == DEFAULT_EMBEDDING_MODEL
    await svc.set(EMBEDDING_MODEL, "other/model")
    assert await get_embedding_model(clean) == "other/model"
