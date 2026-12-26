import asyncio
import logging
import uuid
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings

logger = logging.getLogger(__name__)
_missing_key_warned = False


def _check_ffmpeg(proc) -> None:
    if proc.returncode != 0:
        err = proc.stderr
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {(err or '')[-500:]}")


async def get_api_key(session: AsyncSession | None = None) -> str:
    global _missing_key_warned
    if session is not None:
        from app.services.setting_keys import OPENROUTER_API_KEY
        from app.services.settings_service import SettingsService

        key = await SettingsService(session).get_str(OPENROUTER_API_KEY)
    else:
        key = settings.openrouter_api_key
    if not key and not _missing_key_warned:
        _missing_key_warned = True
        logger.warning("OpenRouter API key is not set (neither env nor settings). AI features will fail.")
    return key


RETRY_ATTEMPTS = 6
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 60.0


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    """Retry-After (seconds) when given, else exponential backoff: 2, 4, 8, 16, 32 s."""
    if response is not None:
        try:
            return min(max(float(response.headers.get("Retry-After", "")), 0.0), MAX_RETRY_DELAY)
        except ValueError:
            pass
    return min(2.0 ** (attempt + 1), MAX_RETRY_DELAY)


class OpenRouterClient:
    def __init__(self, api_key: str | None = None):
        self.base_url = settings.openrouter_base_url
        self.api_key = api_key or settings.openrouter_api_key
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        self._http = httpx.AsyncClient(timeout=600)

    async def close(self):
        await self._http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def _post(self, path: str, json: dict) -> dict:
        response = await self._http.post(
            f"{self.base_url}/{path}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=json,
        )
        response.raise_for_status()
        return response.json()

    async def _post_with_retry(self, path: str, json: dict) -> dict:
        """POST, retrying rate limits and transient server errors with backoff."""
        for attempt in range(RETRY_ATTEMPTS):
            try:
                return await self._post(path, json)
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in RETRY_STATUSES or attempt == RETRY_ATTEMPTS - 1:
                    raise
                delay = _retry_delay(e.response, attempt)
                logger.warning("OpenRouter %s returned %d; retrying in %.0fs", path, e.response.status_code, delay)
            except httpx.TransportError as e:
                if attempt == RETRY_ATTEMPTS - 1:
                    raise
                delay = _retry_delay(None, attempt)
                logger.warning("OpenRouter %s failed (%r); retrying in %.0fs", path, e, delay)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def prompt_price(self, model: str) -> float | None:
        """USD per input token from OpenRouter's model listings, or None when not listed."""
        for path in ("embeddings/models", "models"):
            response = await self._http.get(
                f"{self.base_url}/{path}", headers={"Authorization": f"Bearer {self.api_key}"}
            )
            if response.status_code != 200:
                continue
            for item in response.json().get("data") or []:
                if item.get("id") == model:
                    try:
                        price = float((item.get("pricing") or {}).get("prompt"))
                    except (TypeError, ValueError):
                        return None
                    return price if price >= 0 else None
        return None

    def _is_whisper_model(self, model: str) -> bool:
        ml = model.lower()
        return not any(kw in ml for kw in ["gpt-audio", "audio-preview", "voxtral-small", "gemini"])

    async def transcribe_with_timestamps(self, model: str, audio_path: Path) -> dict:
        if self._is_whisper_model(model):
            return await self._whisper_transcribe(model, audio_path)
        return await self._chat_transcribe(model, audio_path)

    async def _whisper_transcribe(self, model: str, audio_path: Path) -> dict:
        import asyncio
        import base64
        import logging
        import math
        import os
        import subprocess

        log = logging.getLogger(__name__)

        src_path = str(audio_path)
        work_base = str(Path(audio_path).with_name(uuid.uuid4().hex))
        wav_path = work_base + ".wav"
        try:
            proc = await asyncio.to_thread(
                lambda: subprocess.run(
                    ["ffmpeg", "-y", "-i", src_path, "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
                    capture_output=True,
                    timeout=120,
                )
            )
            _check_ffmpeg(proc)

            dur = await asyncio.to_thread(
                lambda: subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        wav_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            )
            total_secs = math.ceil(float(dur.stdout.strip()))

            CHUNK_SECS = 60
            texts = []
            cost = 0.0

            for start in range(0, total_secs, CHUNK_SECS):
                end = min(start + CHUNK_SECS, total_secs)
                chunk_path = work_base + f"_{start}.wav"
                try:
                    proc = await asyncio.to_thread(
                        lambda start=start, end=end, chunk_path=chunk_path: subprocess.run(
                            [
                                "ffmpeg",
                                "-y",
                                "-ss",
                                str(start),
                                "-to",
                                str(end),
                                "-i",
                                wav_path,
                                "-vn",
                                "-ar",
                                "16000",
                                "-ac",
                                "1",
                                "-f",
                                "wav",
                                chunk_path,
                            ],
                            capture_output=True,
                            timeout=120,
                        )
                    )
                    _check_ffmpeg(proc)
                    loop = asyncio.get_running_loop()
                    with open(chunk_path, "rb") as f:
                        chunk_data = await loop.run_in_executor(None, f.read)
                except Exception as exc:
                    log.warning("whisper chunk ffmpeg %d-%d failed: %s", start, end, exc)
                    continue
                finally:
                    if os.path.exists(chunk_path):
                        os.unlink(chunk_path)

                b64 = base64.b64encode(chunk_data).decode()
                for attempt in range(3):
                    try:
                        result = await self._post(
                            "audio/transcriptions",
                            {
                                "model": model,
                                "input_audio": {"data": b64, "format": "wav"},
                            },
                        )
                        t = result.get("text", "")
                        texts.append(t)
                        cost += (result.get("usage") or {}).get("cost", 0) or 0
                        break
                    except Exception:
                        if attempt == 2:
                            log.warning("whisper chunk %d-%d failed after 3 retries", start, end)
                        else:
                            await asyncio.sleep(1)
                await asyncio.sleep(0.5)
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)

        raw_text = " ".join(texts)
        text = raw_text

        if raw_text:
            try:
                formatted = await self._post(
                    "chat/completions",
                    {
                        "model": "openai/gpt-4o-mini",
                        "messages": [
                            {
                                "role": "system",
                                "content": "You format raw speech transcripts into readable paragraphs. Only insert blank lines between paragraphs at natural breaks — never change, add, or remove any words or punctuation.",
                            },
                            {
                                "role": "user",
                                "content": f"Insert blank lines between paragraphs in this transcript at natural topic shifts or speaker changes. Do NOT change any words:\n\n{raw_text}",
                            },
                        ],
                    },
                )
                choices = formatted.get("choices", [])
                if choices:
                    text = choices[0].get("message", {}).get("content", raw_text)
                cost += (formatted.get("usage") or {}).get("cost", 0) or 0
            except Exception:
                text = raw_text

        return {"text": text, "segments": None, "cost": cost}

    async def _chat_transcribe(self, model: str, audio_path: Path) -> dict:
        import asyncio
        import base64
        import os
        import subprocess

        mp3_path = str(audio_path)
        out_path = str(Path(audio_path).with_name(f"{uuid.uuid4().hex}_compressed.mp3"))
        try:
            proc = await asyncio.to_thread(
                lambda: subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        mp3_path,
                        "-vn",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-b:a",
                        "24k",
                        "-f",
                        "mp3",
                        out_path,
                    ],
                    capture_output=True,
                    timeout=120,
                )
            )
            _check_ffmpeg(proc)
            loop = asyncio.get_running_loop()
            with open(out_path, "rb") as f:
                compressed = await loop.run_in_executor(None, f.read)
        finally:
            if os.path.exists(out_path):
                os.unlink(out_path)

        b64 = base64.b64encode(compressed).decode()

        result = await self._post(
            "chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Transcribe this audio exactly as spoken. Format the output into paragraphs based on natural topic shifts or speaker changes — insert blank lines between paragraphs. Return ONLY the transcribed text, no introduction or commentary.",
                            },
                            {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
                        ],
                    }
                ],
            },
        )
        choices = result.get("choices", [])
        if not choices:
            raise ValueError("OpenRouter returned no choices")
        cost = (result.get("usage") or {}).get("cost", 0) or 0
        return {"text": choices[0].get("message", {}).get("content", ""), "segments": None, "cost": cost}

    async def summarize(self, model: str, transcript: str, language: str) -> tuple[str, float]:
        lang_instruction = f"You MUST write the summary in {language}."
        prompt = f"{lang_instruction} Summarize this podcast episode in 3-5 paragraphs:\n\n{transcript}"
        result = await self._post(
            "chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are a helpful assistant that summarizes podcast episodes. Always respond in {language}.",
                    },
                    {"role": "user", "content": prompt},
                ],
            },
        )
        choices = result.get("choices", [])
        if not choices:
            raise ValueError("OpenRouter returned no choices")
        cost = (result.get("usage") or {}).get("cost", 0) or 0
        return choices[0].get("message", {}).get("content", ""), cost

    async def embed(self, model: str, text: str, dimensions: int | None = None) -> list[float]:
        return (await self.embed_batch(model, [text], dimensions))[0]

    async def embed_with_cost(self, model: str, text: str, dimensions: int | None = None) -> tuple[list[float], float]:
        vectors, cost = await self.embed_batch_with_cost(model, [text], dimensions)
        return vectors[0], cost

    async def embed_batch(self, model: str, texts: list[str], dimensions: int | None = None) -> list[list[float]]:
        vectors, _ = await self.embed_batch_with_cost(model, texts, dimensions)
        return vectors

    async def embed_batch_with_cost(
        self, model: str, texts: list[str], dimensions: int | None = None
    ) -> tuple[list[list[float]], float]:
        """Embed many texts in one request. ``dimensions`` is only sent when not None."""
        payload: dict = {"model": model, "input": texts}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        result = await self._post_with_retry("embeddings", payload)
        # `or []` guards against an explicit null in the API response
        data = result.get("data") or []
        if not data:
            raise ValueError("OpenRouter returned no embedding data")
        if len(data) != len(texts):
            raise ValueError(f"OpenRouter returned {len(data)} embeddings for {len(texts)} inputs")
        ordered = sorted(enumerate(data), key=lambda pair: pair[1].get("index", pair[0]))
        if [item.get("index", i) for i, item in ordered] != list(range(len(texts))):
            raise ValueError("OpenRouter returned duplicate or missing embedding indices")
        cost = (result.get("usage") or {}).get("cost", 0) or 0
        return [item.get("embedding") or [] for _, item in ordered], cost
