import logging
import math

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app import auth
from app.adapters.abs import ABSSourceAdapter
from app.database import get_db
from app.models.setting import Setting
from app.services import costs, cutover, notify, reembed, setting_keys
from app.services.embedder import get_embedding_config
from app.services.queue_manager import episode_queue
from app.services.settings_service import SettingsService, get_max_concurrent_processing

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])

VALID_KEYS = {
    "openrouter_api_key",
    "transcription_model",
    "summarization_model",
    "embedding_model",
    "semantic_distance_threshold",
    "self_hosted_whisper_url",
    "abs_url",
    "abs_api_key",
    setting_keys.NOTIFY_URL,
    setting_keys.NOTIFY_ON_READY,
    setting_keys.MONTHLY_BUDGET_USD,
    setting_keys.RERANK_MODEL,
    setting_keys.RERANK_PORTAL,
    setting_keys.EMBEDDING_DIMENSIONS,
    setting_keys.EMBEDDING_QUERY_PREFIX,
    setting_keys.MAX_CONCURRENT_PROCESSING,
}

SECRET_KEYS = {k for k in VALID_KEYS if k.endswith(("_api_key", "_token", "_secret", "_password"))} | {
    # May embed a Home Assistant webhook id or an ntfy token.
    setting_keys.NOTIFY_URL,
}


def _secret_hint(value: str) -> str:
    return "…" + value[-4:] if len(value) >= 8 else ""


def _is_masked_echo(value: str, stored: str | None) -> bool:
    if not value.strip():
        return True
    if not stored:
        return False
    tail = stored[-4:]
    return value in (_secret_hint(stored), "••••" + tail)


class AuthUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    username: str | None = None
    password: str | None = None


@router.get("")
async def get_settings(db: AsyncSession = Depends(get_db)):
    result = await db.execute(Setting.__table__.select().where(Setting.key.in_(VALID_KEYS)))
    rows = result.fetchall()
    data: dict = {row.key: row.value for row in rows}
    for key in SECRET_KEYS:
        stored = data.get(key) or ""
        data[key] = {"value": "", "is_set": bool(stored), "hint": _secret_hint(stored)}
    return data


@router.put("")
async def update_settings(
    body: dict[str, str],
    db: AsyncSession = Depends(get_db),
):
    budget = body.get(setting_keys.MONTHLY_BUDGET_USD, "").strip()
    if budget:
        try:
            valid = float(budget) >= 0 and math.isfinite(float(budget))
        except ValueError:
            valid = False
        if not valid:
            raise HTTPException(status_code=422, detail="monthly_budget_usd must be a non-negative number")
    dims = body.get(setting_keys.EMBEDDING_DIMENSIONS, "").strip()
    if dims and dims not in {str(d) for d in setting_keys.SUPPORTED_EMBEDDING_DIMENSIONS}:
        raise HTTPException(
            status_code=422,
            detail=f"embedding_dimensions must be one of {list(setting_keys.SUPPORTED_EMBEDDING_DIMENSIONS)}",
        )
    concurrency = body.get(setting_keys.MAX_CONCURRENT_PROCESSING, "").strip()
    lo, hi = setting_keys.MIN_CONCURRENT_PROCESSING, setting_keys.MAX_CONCURRENT_PROCESSING_LIMIT
    if concurrency and not (concurrency.isascii() and concurrency.isdigit() and lo <= int(concurrency) <= hi):
        raise HTTPException(status_code=422, detail=f"max_concurrent_processing must be an integer from {lo} to {hi}")
    before = await get_embedding_config(db)
    workers_before = await get_max_concurrent_processing(db)
    for key, value in body.items():
        if key in VALID_KEYS:
            existing = await db.get(Setting, key)
            old_value = existing.value if existing else None
            if key in SECRET_KEYS and _is_masked_echo(value, old_value):
                continue
            if existing:
                existing.value = value
            else:
                db.add(Setting(key=key, value=value))
    await db.flush()
    after = await get_embedding_config(db)
    changed = (after.model, after.dimensions) != (before.model, before.dimensions)
    if changed and await _cutover_in_progress():
        await db.rollback()
        raise HTTPException(status_code=409, detail="Finish or cancel the current cutover first")
    if changed and await cutover.previous_chunks_remain(db):
        # Overwriting the previous config would hide its not-yet-migrated episodes from search.
        await db.rollback()
        raise HTTPException(status_code=409, detail="Resume or finish the current cutover first")
    if changed:
        await reembed.confirm_target(db)
        # Search keeps reading the old vectors (dual-read) until the re-embed finishes.
        await cutover.set_previous(db, before.model, before.dimensions)
    await db.commit()
    workers_after = await get_max_concurrent_processing(db)
    if workers_after != workers_before:
        episode_queue.resize(workers_after)

    response: dict = {"status": "saved"}
    # Re-embeds (paid) only start here, on an explicit change, never at startup.
    if changed:
        response["reembed"] = await reembed.trigger_reembed(after.model)
    return response


async def _cutover_in_progress() -> bool:
    return (await reembed.get_status())["status"] in ("running", "paused", "interrupted", "error")


@router.get("/auth")
async def get_auth_settings(db: AsyncSession = Depends(get_db)):
    enabled_row = await db.get(Setting, auth.AUTH_MAIN_ENABLED)
    user_row = await db.get(Setting, auth.AUTH_MAIN_USERNAME)
    return {
        "enabled": bool(enabled_row and enabled_row.value == "1"),
        "username": (user_row.value if user_row else "") or "",
    }


async def _set_setting(db: AsyncSession, key: str, value: str) -> None:
    row = await db.get(Setting, key)
    if row:
        row.value = value
    else:
        db.add(Setting(key=key, value=value))


@router.put("/auth")
async def update_auth_settings(body: AuthUpdate, db: AsyncSession = Depends(get_db)):
    enabled_row = await db.get(Setting, auth.AUTH_MAIN_ENABLED)

    if body.username is not None:
        await _set_setting(db, auth.AUTH_MAIN_USERNAME, body.username.strip())

    if body.password is not None:
        if body.password.strip():
            await _set_setting(
                db,
                auth.AUTH_MAIN_PASSWORD_HASH,
                auth.hash_password(body.password),
            )

    user_row = await db.get(Setting, auth.AUTH_MAIN_USERNAME)
    hash_row = await db.get(Setting, auth.AUTH_MAIN_PASSWORD_HASH)
    has_username = bool(user_row and user_row.value and user_row.value.strip())
    has_password = bool(hash_row and hash_row.value)

    resulting_enabled = body.enabled if body.enabled is not None else bool(enabled_row and enabled_row.value == "1")

    if resulting_enabled and not (has_username and has_password):
        await db.rollback()
        raise HTTPException(
            status_code=400,
            detail="Set a username and password before enabling login.",
        )

    if body.enabled is not None:
        await _set_setting(db, auth.AUTH_MAIN_ENABLED, "1" if body.enabled else "0")

    await db.commit()
    auth.invalidate_main_auth_cache()
    return {"status": "saved"}


@router.get("/reembed/status")
async def reembed_status():
    return await reembed.get_status()


@router.get("/reembed/estimate")
async def reembed_estimate(target_model: str | None = None, dimensions: str = "", db: AsyncSession = Depends(get_db)):
    """Estimate for a (possibly not yet saved) config; defaults to the current one."""
    dims = dimensions.strip()
    if dims and dims not in {str(d) for d in setting_keys.SUPPORTED_EMBEDDING_DIMENSIONS}:
        raise HTTPException(status_code=422, detail="Unsupported embedding dimensions")
    model = (target_model or "").strip() or (await get_embedding_config(db)).model
    return await reembed.estimate(model, int(dims) if dims else None)


@router.post("/reembed/start")
async def reembed_start(db: AsyncSession = Depends(get_db)):
    """Re-embed now / resume. Idempotent: a running re-embed is left alone."""
    if reembed.is_running():
        return {"started": False, "reason": "already_running"}
    await costs.ensure_budget_available(db)
    config = await get_embedding_config(db)
    await reembed.confirm_target(db)
    await db.commit()
    return await reembed.trigger_reembed(config.model)


@router.post("/reembed/finish", status_code=202)
async def reembed_finish(db: AsyncSession = Depends(get_db)):
    """Guarded drop of the legacy 3072 index; VACUUM ANALYZE runs in the background (see status)."""
    if reembed.is_running() or await reembed.count_pending_current(db) > 0:
        raise HTTPException(status_code=409, detail="Re-embedding is not finished yet.")
    if await cutover.get_previous(db) is not None:
        raise HTTPException(status_code=409, detail="The cutover is still active.")
    await db.rollback()  # release the read snapshot before VACUUM
    return await cutover.finish()


@router.post("/reembed/cancel")
async def reembed_cancel():
    return await reembed.cancel_reembed()


def _classify_chat_model(mid: str, modality: str) -> list[str]:
    ml = mid.lower()
    mod = modality.lower()
    cats = []

    if "embed" in ml:
        cats.append("embedding")
        return cats

    has_slash = "/" in mid
    accepts_audio = "audio" in mod and "->text" in mod
    is_transcription_only = mod == "audio->transcription"

    if is_transcription_only:
        pass
    elif accepts_audio and has_slash:
        cats.append("chat_audio")
        cats.append("chat")
    elif has_slash:
        cats.append("chat")

    return cats


@router.get("/models")
async def list_models(db: AsyncSession = Depends(get_db)):
    setting = await db.get(Setting, "openrouter_api_key")
    api_key = setting.value if setting else ""

    defaults = {
        "transcription": [
            "openai/whisper-1",
            "openai/whisper-large-v3",
            "openai/whisper-large-v3-turbo",
            "openai/gpt-4o-mini-transcribe",
            "openai/gpt-4o-transcribe",
            "google/chirp-3",
            "mistralai/voxtral-mini-transcribe",
            "qwen/qwen3-asr-flash-2026-02-10",
        ],
        "chat_audio": [
            "openai/gpt-audio-mini",
            "openai/gpt-audio",
            "openai/gpt-4o-audio-preview",
            "mistralai/voxtral-small-24b-2507",
            "google/gemini-2.0-flash-001",
        ],
        "chat": [
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001",
            "deepseek/deepseek-chat",
            "qwen/qwen-plus",
            "mistralai/mistral-small-3.1-24b-instruct",
        ],
        "embedding": [
            "openai/text-embedding-3-large",
        ],
    }

    if not api_key:
        return defaults

    async with httpx.AsyncClient(timeout=30) as client:
        headers = {"Authorization": f"Bearer {api_key}"}

        resp = await client.get(
            "https://openrouter.ai/api/v1/models?output_modalities=transcription",
            headers=headers,
        )
        transcription_models = set()
        if resp.status_code == 200:
            for m in resp.json().get("data", []):
                transcription_models.add(m.get("id", ""))

        resp = await client.get(
            "https://openrouter.ai/api/v1/models",
            headers=headers,
        )
        chat_audio_set = set()
        chat_set = set()
        embedding_set = set()

        if resp.status_code == 200:
            for m in resp.json().get("data", []):
                mid = m.get("id", "")
                arch = m.get("architecture", {}) or {}
                modality = arch.get("modality", "")
                for cat in _classify_chat_model(mid, modality):
                    if cat == "chat_audio":
                        chat_audio_set.add(mid)
                    elif cat == "chat":
                        chat_set.add(mid)
                    elif cat == "embedding":
                        embedding_set.add(mid)

        # Embedding models are only listed here, not in /models.
        resp = await client.get(
            "https://openrouter.ai/api/v1/embeddings/models",
            headers=headers,
        )
        if resp.status_code == 200:
            for m in resp.json().get("data", []):
                if mid := m.get("id", ""):
                    embedding_set.add(mid)

    return {
        "transcription": sorted(transcription_models | set(defaults["transcription"])),
        "chat_audio": sorted(chat_audio_set | set(defaults["chat_audio"])),
        "chat": sorted(chat_set | set(defaults["chat"])),
        "embedding": sorted(embedding_set | set(defaults["embedding"])),
    }


@router.get("/abs/test")
async def test_abs_connection(db: AsyncSession = Depends(get_db)):
    abs_url_setting = await db.get(Setting, "abs_url")
    abs_key_setting = await db.get(Setting, "abs_api_key")
    url = (abs_url_setting.value if abs_url_setting else "").strip()
    key = (abs_key_setting.value if abs_key_setting else "").strip()
    if not url or not key:
        return {"ok": False, "error": "ABS URL and API key are required"}
    async with ABSSourceAdapter(abs_url=url, api_key=key) as adapter:
        try:
            await adapter.get_libraries()
            return {"ok": True}
        except Exception:
            logger.exception("ABS connection test failed")
            return {"ok": False, "error": "Connection failed"}


@router.post("/notify/test")
async def test_notify(db: AsyncSession = Depends(get_db)):
    url = (await SettingsService(db).get_str(setting_keys.NOTIFY_URL)).strip()
    if not url:
        return {"ok": False, "error": "Notification URL is not set"}
    try:
        await notify.send(url, "test", "Podcast search test", "Notifications are working.")
        return {"ok": True}
    except Exception as e:
        logger.warning("Notification test failed: %s", notify.describe_error(e))
        return {"ok": False, "error": "Notification failed"}
