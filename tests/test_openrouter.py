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


def _mock_post(client, payload):
    mock_post = patch.object(client._http, "post", new_callable=AsyncMock)
    started = mock_post.start()
    resp = Mock()
    resp.status_code = 200
    resp.json = Mock(return_value=payload)
    started.return_value = resp
    return mock_post, started


@pytest.mark.asyncio
async def test_embed_batch_sends_dimensions_and_orders_by_index():
    client = OpenRouterClient()
    payload = {
        "data": [{"index": 1, "embedding": [1.0]}, {"index": 0, "embedding": [0.0]}],
        "usage": {"cost": 0.01},
    }
    patcher, mock_post = _mock_post(client, payload)
    try:
        assert await client.embed_batch("m", ["a", "b"], dimensions=2048) == [[0.0], [1.0]]
        sent = mock_post.call_args.kwargs["json"]
        assert sent == {"model": "m", "input": ["a", "b"], "dimensions": 2048}
        assert await client.embed_batch_with_cost("m", ["a", "b"]) == ([[0.0], [1.0]], 0.01)
    finally:
        patcher.stop()
        await client.close()


@pytest.mark.asyncio
async def test_embed_batch_length_mismatch_raises():
    client = OpenRouterClient()
    patcher, _ = _mock_post(client, {"data": [{"index": 0, "embedding": [0.0]}]})
    try:
        with pytest.raises(ValueError):
            await client.embed_batch("m", ["a", "b"])
    finally:
        patcher.stop()
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [[0, 0], [0, 2]], ids=["duplicate", "missing"])
async def test_embed_batch_rejects_bad_indices(indices):
    client = OpenRouterClient()
    data = [{"index": i, "embedding": [float(i)]} for i in indices]
    patcher, _ = _mock_post(client, {"data": data})
    try:
        with pytest.raises(ValueError):
            await client.embed_batch("m", ["a", "b"])
    finally:
        patcher.stop()
        await client.close()


@pytest.mark.asyncio
async def test_embed_omits_dimensions_when_none():
    client = OpenRouterClient()
    patcher, mock_post = _mock_post(client, {"data": [{"index": 0, "embedding": [0.5]}]})
    try:
        assert await client.embed("m", "t") == [0.5]
        assert "dimensions" not in mock_post.call_args.kwargs["json"]
    finally:
        patcher.stop()
        await client.close()


def _resp(status: int, body: dict | None = None, headers: dict | None = None):
    import httpx

    request = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
    return httpx.Response(status, json=body or {}, headers=headers or {}, request=request)


@pytest.mark.asyncio
async def test_embed_batch_retries_rate_limit_then_succeeds():
    ok = {"data": [{"index": 0, "embedding": [1.0]}], "usage": {"cost": 0.01}}
    async with OpenRouterClient(api_key="k") as client:
        client._http.post = AsyncMock(
            side_effect=[_resp(429, headers={"Retry-After": "2"}), _resp(503), _resp(200, ok)]
        )
        with patch("app.services.openrouter.asyncio.sleep", new=AsyncMock()) as sleep:
            assert await client.embed_batch_with_cost("m", ["a"]) == ([[1.0]], 0.01)
    assert client._http.post.await_count == 3
    assert sleep.await_args_list[0].args[0] == 2  # honours Retry-After


@pytest.mark.asyncio
async def test_embed_batch_gives_up_after_repeated_rate_limits():
    import httpx

    async with OpenRouterClient(api_key="k") as client:
        client._http.post = AsyncMock(return_value=_resp(429))
        with patch("app.services.openrouter.asyncio.sleep", new=AsyncMock()):
            with pytest.raises(httpx.HTTPStatusError):
                await client.embed_batch_with_cost("m", ["a"])
    assert client._http.post.await_count == 6


@pytest.mark.asyncio
async def test_embed_batch_does_not_retry_client_errors():
    import httpx

    async with OpenRouterClient(api_key="k") as client:
        client._http.post = AsyncMock(return_value=_resp(400))
        with pytest.raises(httpx.HTTPStatusError):
            await client.embed_batch_with_cost("m", ["a"])
    assert client._http.post.await_count == 1
