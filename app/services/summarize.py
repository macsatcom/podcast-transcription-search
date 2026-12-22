import logging

from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.setting_keys import DEFAULT_SUMMARIZATION_MODEL, SUMMARIZATION_MODEL
from app.services.settings_service import SettingsService

logger = logging.getLogger(__name__)


async def generate_summary(session, full_text: str, language: str | None) -> tuple[str, float]:
    model = await SettingsService(session).get_str(SUMMARIZATION_MODEL, DEFAULT_SUMMARIZATION_MODEL)
    api_key = await get_api_key(session)

    async with OpenRouterClient(api_key=api_key) as client:
        summary, cost = await client.summarize(model, full_text, language or "english")
        return summary, cost
