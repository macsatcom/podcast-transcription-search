import logging
from pathlib import Path

from app.services.openrouter import OpenRouterClient, get_api_key
from app.services.setting_keys import (
    DEFAULT_SELF_HOSTED_WHISPER_URL,
    DEFAULT_TRANSCRIPTION_MODEL,
    SELF_HOSTED_WHISPER_URL,
    TRANSCRIPTION_MODEL,
)
from app.services.settings_service import SettingsService
from app.services.whisper_client import detect_audio_language, transcribe_local, transcribe_self_hosted

logger = logging.getLogger(__name__)


async def transcribe_audio(session, audio_path: Path) -> tuple[str, dict | None, str, float]:
    svc = SettingsService(session)
    model = await svc.get_str(TRANSCRIPTION_MODEL, DEFAULT_TRANSCRIPTION_MODEL)

    if model == "local-whisper":
        text, segs = await transcribe_local(audio_path)
        return text, segs, model, 0.0

    if model == "self-hosted-whisper":
        url = await svc.get_str(SELF_HOSTED_WHISPER_URL, DEFAULT_SELF_HOSTED_WHISPER_URL)
        language = await detect_audio_language(audio_path, url)
        text, segs = await transcribe_self_hosted(audio_path, url, language=language)
        return text, segs, model, 0.0

    api_key = await get_api_key(session)
    async with OpenRouterClient(api_key=api_key) as client:
        result = await client.transcribe_with_timestamps(model, audio_path)
        full_text = result.get("text", "")
        segments = result.get("segments", None)
        cost = result.get("cost", 0.0)
        return full_text, segments, model, cost
