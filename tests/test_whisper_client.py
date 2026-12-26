from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.services import whisper_client


@pytest.fixture
def post():
    calls = []

    async def fake_post(url, audio_path, data):
        calls.append(data)
        return {"text": "hello", "segments": [], "language": data.get("_lang_reply", "en")}

    with (
        patch.object(whisper_client, "_post_whisper", side_effect=fake_post),
        patch.object(whisper_client, "_discover_endpoint", AsyncMock(return_value="/inference")),
    ):
        yield calls


async def test_self_hosted_sends_anti_loop_settings_and_never_translates(post):
    await whisper_client.transcribe_self_hosted(Path("a.mp3"), "http://w", language="en")
    data = post[0]
    assert data["max_context"] == "0"
    assert data["suppress_nst"] == "true"
    assert data["translate"] == "false"
    assert data["language"] == "en"


async def test_self_hosted_without_language_lets_whisper_decide(post):
    await whisper_client.transcribe_self_hosted(Path("a.mp3"), "http://w")
    assert post[0]["language"] == "auto"
    assert post[0]["translate"] == "false"


@pytest.mark.parametrize(
    "replies,expected",
    [
        (["en", "en", "en"], "en"),
        (["da", "unknown", "da"], "da"),
        (["en", "en", "da"], None),  # clips disagree: never force one language on the other
        (["unknown", "unknown", "en"], None),  # one clip is not enough
    ],
)
async def test_detect_language_from_clips_in_the_middle(replies, expected, tmp_path):
    replies_iter = iter(replies)
    starts = []

    async def fake_extract(src, start, seconds, dest):
        starts.append(start)
        dest.write_bytes(b"x")

    async def fake_post(url, audio_path, data):
        assert data["translate"] == "false"
        return {"text": "", "language": next(replies_iter)}

    with (
        patch.object(whisper_client, "_audio_duration", AsyncMock(return_value=3600.0)),
        patch.object(whisper_client, "_extract_clip", side_effect=fake_extract),
        patch.object(whisper_client, "_post_whisper", side_effect=fake_post),
        patch.object(whisper_client, "_discover_endpoint", AsyncMock(return_value="/inference")),
    ):
        assert await whisper_client.detect_audio_language(tmp_path / "a.mp3", "http://w") == expected
    # 25 %, 50 % and 75 % into the episode, never the start where the ads are.
    assert starts == [900.0, 1800.0, 2700.0]


async def test_detect_language_failure_falls_back_to_auto(tmp_path):
    with patch.object(whisper_client, "_audio_duration", AsyncMock(side_effect=RuntimeError("ffprobe"))):
        assert await whisper_client.detect_audio_language(tmp_path / "a.mp3", "http://w") is None
