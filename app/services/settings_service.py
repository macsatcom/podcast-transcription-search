"""Single source of truth for reading and writing settings.

Lookup order for a key: non-empty DB value, then the env attribute of the same
name on ``app.config.settings`` (if it exists and is non-empty), then the default.
"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings as env_settings
from app.models.setting import Setting
from app.services.setting_keys import DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class SettingsService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_str(self, key: str, default: str = "") -> str:
        row = await self.session.get(Setting, key)
        if row is not None and row.value:
            return row.value
        env_value = getattr(env_settings, key, None)
        if env_value:
            return str(env_value)
        return default

    async def get_int(self, key: str, default: int) -> int:
        raw = await self.get_str(key)
        if not raw:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid integer setting %s=%r, falling back to %r", key, raw, default)
            return default

    async def get_float(self, key: str, default: float) -> float:
        raw = await self.get_str(key)
        if not raw:
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid float setting %s=%r, falling back to %r", key, raw, default)
            return default

    async def set(self, key: str, value: str) -> None:
        row = await self.session.get(Setting, key)
        if row is not None:
            row.value = value
        else:
            self.session.add(Setting(key=key, value=value))
        await self.session.flush()


async def get_embedding_model(session: AsyncSession) -> str:
    return await SettingsService(session).get_str(EMBEDDING_MODEL, DEFAULT_EMBEDDING_MODEL)
