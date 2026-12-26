import asyncio
import logging
import re
from pathlib import Path

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

_endpoint_cache: dict[str, str] = {}


def _format_text(text: str | None, segments: list[dict] | None, gap_threshold: float = 1.5) -> str:
    text = text or ""
    if not segments:
        return text

    parts = []
    for i, seg in enumerate(segments):
        chunk = seg.get("text", "").strip()
        if not chunk:
            continue
        gap = segments[i + 1].get("start", 0) - seg.get("end", 0) if i + 1 < len(segments) else 0
        if gap > gap_threshold:
            parts.append(f"{chunk}\n\n")
        elif i + 1 < len(segments):
            parts.append(f"{chunk} ")
        else:
            parts.append(chunk)

    return "".join(parts).strip()


async def _discover_endpoint(whisper_url: str) -> str:
    if whisper_url in _endpoint_cache:
        return _endpoint_cache[whisper_url]

    base = whisper_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(base + "/")
            resp.raise_for_status()
            m = re.search(r'<form[^>]*\s+action="([^"]+)"', resp.text)
            endpoint = m.group(1) if m else "/inference"
    except Exception:
        endpoint = "/inference"

    _endpoint_cache[whisper_url] = endpoint
    return endpoint


async def transcribe_local(audio_path: Path, language: str | None = None) -> tuple[str, list | None]:
    params = {"task": "transcribe", "response_format": "json"}
    if language:
        params["language"] = language

    with open(audio_path, "rb") as audio_file:
        files = {"audio_file": ("audio.mp3", audio_file, "audio/mpeg")}
        async with httpx.AsyncClient(timeout=7200) as client:
            response = await client.post(
                f"{settings.local_whisper_url}/asr",
                data=params,
                files=files,
            )
        response.raise_for_status()
        result = response.json()
        segments = result.get("segments")
        raw = result.get("text", "")
        text = _format_text(raw, segments)
        return text, segments


# whisper.cpp settings sent with every request (older servers keep request
# settings between calls, so each one is always explicit):
# - max_context=0: don't feed the previous text back in, which is what makes
#   whisper.cpp loop on one sentence for the rest of an episode;
# - suppress_nst: no invented subtitles over music and silence;
# - translate=false: podcasts are always transcribed in their own language.
_SELF_HOSTED_BASE = {
    "response_format": "verbose_json",
    "temperature": "0.0",
    "temperature_inc": "0.2",
    "max_context": "0",
    "suppress_nst": "true",
    "translate": "false",
    "detect_language": "false",
}
# Language is detected on clips from inside the episode: inserted ads at the
# start are often in another language than the podcast.
LANGUAGE_CLIP_POSITIONS = (0.25, 0.50, 0.75)
LANGUAGE_CLIP_SECONDS = 30


async def _post_whisper(url: str, audio_path: Path, data: dict) -> dict:
    with open(audio_path, "rb") as audio_file:
        files = {"file": ("audio.mp3", audio_file, "audio/mpeg")}
        async with httpx.AsyncClient(timeout=7200) as client:
            response = await client.post(url, data=data, files=files)
    response.raise_for_status()
    result = response.json()
    return result if isinstance(result, dict) else {"text": str(result)}


async def _run(*cmd: str) -> str:
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(), timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {err.decode(errors='replace')[-300:]}")
    return out.decode()


async def _audio_duration(path: Path) -> float:
    out = await _run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path))
    return float(out.strip())


async def _extract_clip(src: Path, start: float, seconds: int, dest: Path) -> None:
    await _run(
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.1f}",
        "-t",
        str(seconds),
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(dest),
    )


async def detect_audio_language(audio_path: Path, whisper_url: str) -> str | None:
    """Whisper language code agreed on by clips from inside the episode, else None (auto).

    At least two clips must name a language and none may disagree: a mixed episode
    is left to whisper's own per-file detection rather than forced into one language.
    """
    try:
        duration = await _audio_duration(audio_path)
        url = f"{whisper_url.rstrip('/')}{await _discover_endpoint(whisper_url)}"
        found = []
        for position in LANGUAGE_CLIP_POSITIONS:
            clip = audio_path.with_name(f"{audio_path.stem}.lang{int(position * 100)}.wav")
            try:
                await _extract_clip(audio_path, duration * position, LANGUAGE_CLIP_SECONDS, clip)
                result = await _post_whisper(url, clip, {**_SELF_HOSTED_BASE, "language": "auto"})
            finally:
                clip.unlink(missing_ok=True)
            lang = str(result.get("language") or "").lower()
            if lang and lang != "unknown":
                found.append(lang)
    except Exception:
        logger.warning("Language detection failed for %s; whisper decides", audio_path, exc_info=True)
        return None
    if len(found) >= 2 and len(set(found)) == 1:
        return found[0]
    logger.info("Language clips for %s disagree or are unclear (%s); whisper decides", audio_path, found)
    return None


async def transcribe_self_hosted(
    audio_path: Path, whisper_url: str, language: str | None = None
) -> tuple[str, list | None]:
    endpoint = await _discover_endpoint(whisper_url)
    data = {**_SELF_HOSTED_BASE, "language": language or "auto"}
    result = await _post_whisper(f"{whisper_url.rstrip('/')}{endpoint}", audio_path, data)
    segments = result.get("segments")
    text = _format_text(result.get("text", ""), segments)
    return text, segments
