from unittest.mock import AsyncMock, Mock, patch

import pytest

from app.config import settings
from app.services.openrouter import OpenRouterClient


@pytest.fixture(autouse=True)
def set_api_key():
    settings.openrouter_api_key = "test-key"


@pytest.mark.asyncio
async def test_summarize():
    client = OpenRouterClient()
    mock_response = {"choices": [{"message": {"content": "This is a summary."}}]}
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_response_instance = AsyncMock()
        mock_response_instance.status_code = 200
        mock_response_instance.json = Mock(return_value=mock_response)
        mock_post.return_value = mock_response_instance
        result = await client.summarize("test-model", "Some transcript text", "danish")
        assert result[0] == "This is a summary."
    await client.close()


@pytest.mark.asyncio
async def test_embed():
    client = OpenRouterClient()
    mock_response = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_response_instance = AsyncMock()
        mock_response_instance.status_code = 200
        mock_response_instance.json = Mock(return_value=mock_response)
        mock_post.return_value = mock_response_instance
        result = await client.embed("test-model", "test text")
        assert result == [0.1, 0.2, 0.3]
    await client.close()


@pytest.mark.asyncio
async def test_embed_with_cost_returns_usage_cost():
    client = OpenRouterClient()
    mock_response = {"data": [{"embedding": [0.1]}], "usage": {"cost": 0.0002}}
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_response_instance = AsyncMock()
        mock_response_instance.status_code = 200
        mock_response_instance.json = Mock(return_value=mock_response)
        mock_post.return_value = mock_response_instance
        assert await client.embed_with_cost("m", "t") == ([0.1], 0.0002)
        mock_response_instance.json = Mock(return_value={"data": [{"embedding": [0.1]}]})
        assert await client.embed_with_cost("m", "t") == ([0.1], 0.0)
    await client.close()


def _fake_run_failing(created):
    import subprocess

    def run(args, **kwargs):
        out = args[-1]
        if args[0] == "ffmpeg":
            with open(out, "wb") as f:
                f.write(b"partial")
            created.append(out)
            return subprocess.CompletedProcess(args, 1, b"", b"x" * 1000 + b"Invalid data found")
        return subprocess.CompletedProcess(args, 0, "60\n", "")

    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["_chat_transcribe", "_whisper_transcribe"])
async def test_ffmpeg_failure_raises_with_stderr_and_cleans_up(tmp_path, method):
    import os

    src = tmp_path / "ep.mp3"
    src.write_bytes(b"audio")
    created: list[str] = []
    client = OpenRouterClient()
    client._post = AsyncMock()
    with patch("subprocess.run", side_effect=_fake_run_failing(created)):
        with pytest.raises(RuntimeError, match="ffmpeg failed.*Invalid data found") as ei:
            await getattr(client, method)("m", src)
    assert len(str(ei.value)) < 700
    assert created and not any(os.path.exists(p) for p in created)
    client._post.assert_not_called()
