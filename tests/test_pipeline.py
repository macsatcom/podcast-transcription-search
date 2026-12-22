from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.services.pipeline import process_episode


@pytest.mark.asyncio
async def test_process_episode_full_flow():
    mock_transcript_text = "This is a test transcript with several words for testing."
    mock_segments = [{"start": 0.0, "end": 5.0, "text": "This is a test transcript"}]
    mock_summary = "Test summary."
    mock_embedding = [0.1] * 3072
    transcript_id = uuid4()

    with (
        patch("app.services.pipeline.async_session") as mock_session_factory,
        patch("app.services.pipeline.RSSSourceAdapter") as mock_adapter_cls,
        patch("app.services.pipeline.transcribe_audio", new_callable=AsyncMock) as mock_transcribe,
        patch("app.services.pipeline.generate_summary", new_callable=AsyncMock) as mock_summarize,
        patch("app.services.pipeline.embed_chunks", new_callable=AsyncMock) as mock_embed,
    ):
        mock_session = AsyncMock()
        mock_session_factory.return_value.__aenter__.return_value = mock_session

        mock_episode = MagicMock()
        mock_episode.status = "new"
        mock_episode.id = uuid4()
        mock_episode.abs_item_id = None
        mock_episode.source_type = "rss"
        mock_episode.audio_url = "https://example.com/episode.mp3"

        mock_transcript = MagicMock()
        mock_transcript.id = transcript_id

        mock_session.get.side_effect = lambda model, id: (
            mock_episode if str(id) == str(mock_episode.id) else mock_transcript
        )

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result

        mock_audio_bytes = MagicMock()
        mock_audio_bytes.read.return_value = b"fake audio data"
        mock_adapter = AsyncMock()
        mock_adapter.fetch_audio.return_value = mock_audio_bytes
        mock_adapter_cls.return_value = mock_adapter

        mock_transcribe.return_value = (mock_transcript_text, mock_segments, "test-model", 0.0)
        mock_summarize.return_value = (mock_summary, 0.0)
        mock_embed.return_value = ("openai/text-embedding-3-large", [mock_embedding])

        await process_episode(mock_episode.id)

        assert mock_episode.status == "ready"


def _status_error(code: int):
    import httpx

    req = httpx.Request("POST", "https://openrouter.ai/api/v1/x")
    return httpx.HTTPStatusError("err", request=req, response=httpx.Response(code, request=req))


@pytest.mark.parametrize(
    ("make_exc", "stage", "expected"),
    [
        (lambda: _status_error(503), "download", "download:"),
        (lambda: _status_error(404), "download", None),
        (lambda: __import__("httpx").ReadTimeout("slow"), "download", "download:"),
        (lambda: _status_error(502), "transcribe", "http5xx:"),
        (lambda: _status_error(429), "transcribe", None),
        (lambda: __import__("httpx").ConnectError("refused"), "transcribe", "http5xx:"),
        (lambda: __import__("httpx").ConnectTimeout("slow connect"), "summarize", "http5xx:"),
        (lambda: __import__("httpx").ReadTimeout("slow read"), "indexing", "timeout:"),
        (lambda: ValueError("bad"), "transcribe", None),
    ],
)
def test_transient_prefix_classification(make_exc, stage, expected):
    from app.services.pipeline import _transient_prefix

    assert _transient_prefix(make_exc(), stage) == expected
