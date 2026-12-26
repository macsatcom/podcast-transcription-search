from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.services.pipeline import process_episode


@pytest.fixture(autouse=True)
def _no_notifications(monkeypatch):
    # MagicMock episodes must not fire real notification tasks.
    monkeypatch.setattr("app.services.notify.spawn", lambda coro: coro.close())


@pytest.mark.asyncio
async def test_process_episode_full_flow(tmp_path):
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

        mock_adapter = AsyncMock()
        mock_adapter.fetch_audio.return_value = tmp_path / "missing.bin"
        mock_adapter_cls.return_value = mock_adapter

        mock_transcribe.return_value = (mock_transcript_text, mock_segments, "test-model", 0.0)
        mock_summarize.return_value = (mock_summary, 0.0)
        mock_embed.return_value = ("openai/text-embedding-3-large", [mock_embedding], 0.0)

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


def _pipeline_mocks(stack, episode):
    session_factory = stack.enter_context(patch("app.services.pipeline.async_session"))
    adapter_cls = stack.enter_context(patch("app.services.pipeline.RSSSourceAdapter"))
    transcribe = stack.enter_context(patch("app.services.pipeline.transcribe_audio", new_callable=AsyncMock))
    summarize = stack.enter_context(patch("app.services.pipeline.generate_summary", new_callable=AsyncMock))
    embed = stack.enter_context(patch("app.services.pipeline.embed_chunks", new_callable=AsyncMock))
    session = AsyncMock()
    session.add = MagicMock()
    session_factory.return_value.__aenter__.return_value = session
    session.get.side_effect = lambda model, id: episode if str(id) == str(episode.id) else MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result
    adapter = AsyncMock()
    adapter_cls.return_value = adapter
    summarize.return_value = ("summary", 0.0)
    embed.return_value = ("embed-model", [], 0.0)
    return adapter, transcribe, summarize


def _rss_episode():
    episode = MagicMock()
    episode.status = "new"
    episode.id = uuid4()
    episode.abs_item_id = None
    episode.audio_url = "https://example.com/episode.mp3"
    return episode


@pytest.mark.asyncio
async def test_pipeline_passes_path_and_deletes_temp_file_on_success(tmp_path):
    from contextlib import ExitStack
    from pathlib import Path

    audio = tmp_path / "audio.bin"
    audio.write_bytes(b"fake audio")
    episode = _rss_episode()
    seen = {}

    with ExitStack() as stack:
        adapter, transcribe, _ = _pipeline_mocks(stack, episode)
        adapter.fetch_audio.return_value = audio

        async def fake_transcribe(session, audio_path):
            seen["arg"] = audio_path
            seen["existed"] = Path(audio_path).exists()
            return "text", [], "m", 0.0

        transcribe.side_effect = fake_transcribe
        await process_episode(episode.id)

    assert episode.status == "ready"
    assert seen["arg"] == audio and isinstance(seen["arg"], Path) and seen["existed"]
    assert not audio.exists()


@pytest.mark.asyncio
async def test_pipeline_deletes_temp_file_when_transcribe_fails(tmp_path):
    from contextlib import ExitStack

    audio = tmp_path / "audio.bin"
    audio.write_bytes(b"fake audio")
    episode = _rss_episode()
    with ExitStack() as stack:
        adapter, transcribe, _ = _pipeline_mocks(stack, episode)
        adapter.fetch_audio.return_value = audio
        transcribe.side_effect = RuntimeError("boom")
        await process_episode(episode.id)
    assert episode.status == "error"
    assert not audio.exists()


@pytest.mark.asyncio
async def test_pipeline_deletes_temp_file_when_later_stage_fails(tmp_path):
    from contextlib import ExitStack

    audio = tmp_path / "audio.bin"
    audio.write_bytes(b"fake audio")
    episode = _rss_episode()
    with ExitStack() as stack:
        adapter, transcribe, summarize = _pipeline_mocks(stack, episode)
        adapter.fetch_audio.return_value = audio
        transcribe.return_value = ("text", [], "m", 0.0)
        summarize.side_effect = RuntimeError("boom")
        await process_episode(episode.id)
    assert episode.status == "error"
    assert not audio.exists()


def test_audio_path_never_buffered_in_memory():
    import inspect
    import re

    from app.adapters import abs as abs_mod
    from app.adapters import rss as rss_mod
    from app.services import pipeline, transcribe, whisper_client

    for mod in (pipeline, abs_mod, rss_mod, transcribe, whisper_client):
        assert "BytesIO" not in inspect.getsource(mod), mod.__name__
    assert not re.search(r"\.read\(\)", inspect.getsource(pipeline))
    assert ".read_bytes(" not in inspect.getsource(whisper_client)


@pytest.mark.asyncio
async def test_self_hosted_whisper_uploads_from_file(tmp_path, httpx_mock):
    from app.services import whisper_client

    audio = tmp_path / "a.audio"
    audio.write_bytes(b"AUDIO-BYTES")
    whisper_client._endpoint_cache["http://whisper.local"] = "/inference"
    httpx_mock.add_response(url="http://whisper.local/inference", json={"text": "hi"})
    text, _ = await whisper_client.transcribe_self_hosted(audio, "http://whisper.local")
    assert text == "hi"
    assert b"AUDIO-BYTES" in httpx_mock.get_requests()[0].read()


@pytest.mark.asyncio
async def test_pipeline_embeds_with_context_header_but_stores_raw_text(tmp_path):
    from app.models.podcast import Podcast
    from app.services.embedder import EMBEDDING_RECIPE

    episode = _rss_episode()
    episode.title = "Afsnit 1"
    podcast = MagicMock()
    podcast.title = "Min Podcast"

    with (
        patch("app.services.pipeline.async_session") as session_factory,
        patch("app.services.pipeline.RSSSourceAdapter") as adapter_cls,
        patch("app.services.pipeline.transcribe_audio", new_callable=AsyncMock) as transcribe,
        patch("app.services.pipeline.generate_summary", new_callable=AsyncMock) as summarize,
        patch("app.services.pipeline.embed_chunks", new_callable=AsyncMock) as embed,
    ):
        session = AsyncMock()
        session.add = MagicMock()
        session_factory.return_value.__aenter__.return_value = session
        session.get.side_effect = lambda model, id: (
            podcast if model is Podcast else episode if str(id) == str(episode.id) else MagicMock()
        )
        result = MagicMock()
        result.scalar_one_or_none.return_value = None
        session.execute.return_value = result
        adapter_cls.return_value = AsyncMock()
        adapter_cls.return_value.fetch_audio.return_value = tmp_path / "missing.bin"
        transcribe.return_value = ("Hej med dig", [], "m", 0.0)
        summarize.return_value = ("Kort resumé.", 0.0)
        embed.return_value = ("embed-model", [[0.1] * 3072], 0.0)

        await process_episode(episode.id)

    assert episode.status == "ready"
    assert embed.await_args.kwargs["header"] == "Podcast: Min Podcast\nEpisode: Afsnit 1\nSummary: Kort resumé.\n\n"
    assert embed.await_args.args[1] == ["Hej med dig"]
    rows = [c for c in session.execute.await_args_list if len(c.args) == 2][-1].args[1]
    assert rows[0]["text"] == "Hej med dig"
    assert rows[0]["embedding_recipe"] == EMBEDDING_RECIPE == "ctx1"


@pytest.mark.asyncio
async def test_saved_search_check_failure_does_not_affect_pipeline(tmp_path):
    with (
        patch("app.services.pipeline.async_session") as mock_session_factory,
        patch("app.services.pipeline.RSSSourceAdapter") as mock_adapter_cls,
        patch("app.services.pipeline.transcribe_audio", new_callable=AsyncMock) as mock_transcribe,
        patch("app.services.pipeline.generate_summary", new_callable=AsyncMock) as mock_summarize,
        patch("app.services.pipeline.embed_chunks", new_callable=AsyncMock) as mock_embed,
        patch("app.services.saved_searches.async_session", side_effect=RuntimeError("db down")),
        patch("app.services.notify.spawn") as mock_spawn,
    ):
        mock_session = AsyncMock()
        mock_session_factory.return_value.__aenter__.return_value = mock_session
        mock_episode = MagicMock()
        mock_episode.status = "new"
        mock_episode.id = uuid4()
        mock_episode.abs_item_id = None
        mock_episode.source_type = "rss"
        mock_session.get.side_effect = lambda model, id: (
            mock_episode if str(id) == str(mock_episode.id) else MagicMock()
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_result
        mock_adapter = AsyncMock()
        mock_adapter.fetch_audio.return_value = tmp_path / "missing.bin"
        mock_adapter_cls.return_value = mock_adapter
        mock_transcribe.return_value = ("text words", [{"start": 0.0, "end": 1.0, "text": "text words"}], "m", 0.0)
        mock_summarize.return_value = ("s", 0.0)
        mock_embed.return_value = ("openai/text-embedding-3-large", [[0.1] * 3072], 0.0)

        await process_episode(mock_episode.id)

        coros = [c.args[0] for c in mock_spawn.call_args_list]
        check = [c for c in coros if c.__name__ == "check_episode"]
        assert len(check) == 1
        for c in coros:
            if c.__name__ == "check_episode":
                await c  # the check fails inside the task and must swallow it
            else:
                c.close()
        assert mock_episode.status == "ready"


@pytest.mark.asyncio
async def test_pipeline_rejects_a_looping_transcript(tmp_path):
    from contextlib import ExitStack

    audio = tmp_path / "audio.bin"
    audio.write_bytes(b"fake audio")
    episode = _rss_episode()
    looping = "So today we talk about the war. " * 30 + " børn og de gamle" * 1500
    with ExitStack() as stack:
        adapter, transcribe, summarize = _pipeline_mocks(stack, episode)
        adapter.fetch_audio.return_value = audio
        transcribe.return_value = (looping, [], "self-hosted-whisper", 0.0)
        await process_episode(episode.id)
    assert episode.status == "error"
    assert "repetition loop" in episode.error_message
    summarize.assert_not_awaited()


@pytest.mark.asyncio
async def test_pipeline_labels_language_by_words_not_letters(tmp_path):
    from contextlib import ExitStack

    audio = tmp_path / "audio.bin"
    audio.write_bytes(b"fake audio")
    episode = _rss_episode()
    # Real case: Danish episodes without many æ/ø/å were labelled "english".
    danish = "Det er en god vin, og den er ikke dyr. Vi har den med i dag, og jeg kan godt lide den. " * 40
    with ExitStack() as stack:
        adapter, transcribe, summarize = _pipeline_mocks(stack, episode)
        adapter.fetch_audio.return_value = audio
        transcribe.return_value = (danish, [], "m", 0.0)
        await process_episode(episode.id)
    assert summarize.await_args.args[2] == "danish"
