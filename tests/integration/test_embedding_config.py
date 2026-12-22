from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import delete

from app.models.setting import Setting
from app.services import embedder, searcher
from app.services.embedder import EmbeddingConfig, get_embedding_config
from app.services.setting_keys import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, EMBEDDING_QUERY_PREFIX

KEYS = [EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_QUERY_PREFIX]


@pytest.fixture
async def clean(db_session):
    await db_session.execute(delete(Setting).where(Setting.key.in_(KEYS)))
    await db_session.flush()
    return db_session


async def test_legacy_model_defaults_to_3072_without_sending_dimensions(clean):
    config = await get_embedding_config(clean)
    assert config == EmbeddingConfig(model="openai/text-embedding-3-large", dimensions=3072, query_prefix="")
    assert config.request_dimensions is None


async def test_legacy_model_with_explicit_dimensions_sends_them(clean):
    clean.add(Setting(key=EMBEDDING_DIMENSIONS, value="2048"))
    await clean.flush()
    config = await get_embedding_config(clean)
    assert config.dimensions == 2048
    assert config.request_dimensions == 2048


async def test_other_model_defaults_to_2048(clean):
    clean.add(Setting(key=EMBEDDING_MODEL, value="qwen/qwen3-embedding-8b"))
    clean.add(Setting(key=EMBEDDING_QUERY_PREFIX, value="Query: "))
    await clean.flush()
    config = await get_embedding_config(clean)
    assert (config.model, config.dimensions, config.query_prefix) == ("qwen/qwen3-embedding-8b", 2048, "Query: ")
    assert config.request_dimensions == 2048


def _fake_client(cls):
    instance = cls.return_value
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=None)
    return instance


async def test_prefix_applied_to_query_not_to_chunks(clean, monkeypatch):
    clean.add(Setting(key=EMBEDDING_QUERY_PREFIX, value="Query: "))
    await clean.flush()

    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr(searcher, "get_api_key", fake_key)
    monkeypatch.setattr(embedder, "get_api_key", fake_key)

    with patch("app.services.searcher.OpenRouterClient") as cls:
        instance = _fake_client(cls)
        instance.embed = AsyncMock(return_value=[0.0] * 3072)
        await searcher.search_semantic(clean, "kaffe")
    instance.embed.assert_awaited_once_with("openai/text-embedding-3-large", "Query: kaffe", dimensions=None)

    with patch("app.services.embedder.OpenRouterClient") as cls:
        instance = _fake_client(cls)
        instance.embed_batch_with_cost = AsyncMock(return_value=([[0.0] * 3072, [1.0] * 3072], 0.5))
        _, vectors, cost = await embedder.embed_chunks(clean, ["a", "b"])
    instance.embed_batch_with_cost.assert_awaited_once_with("openai/text-embedding-3-large", ["a", "b"], None)
    assert vectors == [[0.0] * 3072, [1.0] * 3072]
    assert cost == 0.5


async def test_embed_chunks_batches_and_sums_cost(clean, monkeypatch):
    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr(embedder, "get_api_key", fake_key)
    texts = [str(i) for i in range(embedder.EMBED_BATCH_SIZE + 1)]
    with patch("app.services.embedder.OpenRouterClient") as cls:
        instance = _fake_client(cls)
        instance.embed_batch_with_cost = AsyncMock(
            side_effect=lambda m, batch, d: ([[float(t)] * 3072 for t in batch], 0.25)
        )
        _, vectors, cost = await embedder.embed_chunks(clean, texts)
    assert instance.embed_batch_with_cost.await_count == 2
    assert vectors == [[float(t)] * 3072 for t in texts]
    assert cost == 0.5


async def test_unsupported_dimensions_skip_semantic_search(clean, monkeypatch):
    # The settings API rejects this; a raw DB edit is the only way in.
    clean.add(Setting(key=EMBEDDING_DIMENSIONS, value="1024"))
    await clean.flush()
    with patch("app.services.searcher.OpenRouterClient") as cls:
        result = await searcher.search_semantic(clean, "kaffe")
    cls.assert_not_called()
    assert result["results"] == []


async def test_embed_chunks_prepends_header_to_each_text(clean, monkeypatch):
    async def fake_key(session=None):
        return "k"

    monkeypatch.setattr(embedder, "get_api_key", fake_key)
    with patch("app.services.embedder.OpenRouterClient") as cls:
        instance = _fake_client(cls)
        instance.embed_batch_with_cost = AsyncMock(return_value=([[0.0] * 3072, [1.0] * 3072], 0.1))
        await embedder.embed_chunks(clean, ["a", "b"], header="Podcast: P\n\n")
    instance.embed_batch_with_cost.assert_awaited_once_with(
        "openai/text-embedding-3-large", ["Podcast: P\n\na", "Podcast: P\n\nb"], None
    )
