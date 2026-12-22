import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.services import reranker
from app.services.reranker import rerank


def _items(*ids):
    return [{"episode_id": i, "episode_title": f"T{i}", "snippet": f"<mark>s</mark>{i}"} for i in ids]


def _client(content=None, exc=None):
    client = AsyncMock()
    if exc is not None:
        client._post = AsyncMock(side_effect=exc)
    else:
        client._post = AsyncMock(return_value={"choices": [{"message": {"content": content}}]})
    return client


def _reply(scores):
    return json.dumps({"scores": scores})


@pytest.mark.asyncio
async def test_rerank_reorders_by_llm_scores():
    client = _client(_reply([{"id": "c", "score": 9}, {"id": "a", "score": 5}, {"id": "b", "score": 1}]))
    out = await rerank(client, "m", "q", _items("a", "b", "c"))
    assert [i["episode_id"] for i in out] == ["c", "a", "b"]
    assert out[0]["rerank_score"] == 9
    payload = client._post.call_args.args[1]
    assert payload["temperature"] == 0 and payload["response_format"] == {"type": "json_object"}
    assert "<mark>" not in payload["messages"][1]["content"]


@pytest.mark.asyncio
async def test_rerank_falls_back_on_bad_json():
    items = _items("a", "b", "c")
    out = await rerank(_client("not json"), "m", "q", items)
    assert [i["episode_id"] for i in out] == ["a", "b", "c"]
    assert all("rerank_score" not in i for i in out)


@pytest.mark.asyncio
async def test_rerank_falls_back_on_exception():
    out = await rerank(_client(exc=httpx.ReadTimeout("slow")), "m", "q", _items("a", "b", "c"))
    assert [i["episode_id"] for i in out] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_rerank_falls_back_on_timeout():
    async def slow(*a, **k):
        await asyncio.sleep(1)
        return {"choices": [{"message": {"content": _reply([{"id": "b", "score": 9}])}}]}

    client = AsyncMock()
    client._post = slow
    with patch.object(reranker, "RERANK_TIMEOUT_S", 0.01):
        out = await rerank(client, "m", "q", _items("a", "b"))
    assert [i["episode_id"] for i in out] == ["a", "b"]


@pytest.mark.asyncio
async def test_items_missing_from_llm_reply_keep_relative_order_at_end():
    client = _client(_reply([{"id": "d", "score": 8}, {"id": "b", "score": 3}]))
    out = await rerank(client, "m", "q", _items("a", "b", "c", "d"))
    assert [i["episode_id"] for i in out] == ["d", "b", "a", "c"]
    assert "rerank_score" not in out[2]


@pytest.mark.asyncio
async def test_unknown_ids_and_invalid_scores_are_ignored():
    content = (
        '{"scores":[{"id":"zzz","score":10},{"id":"a","score":"high"},{"id":"b","score":NaN},'
        '{"id":"c","score":true},{"id":"d","score":42},{"id":"d","score":1},{"id":"e","score":-3}]}'
    )
    out = await rerank(_client(content), "m", "q", _items("a", "b", "c", "d", "e"))
    assert [i["episode_id"] for i in out] == ["d", "e", "a", "b", "c"]
    assert out[0]["rerank_score"] == 10 and out[1]["rerank_score"] == 0
    assert all(set(i) <= {"episode_id", "episode_title", "snippet", "rerank_score"} for i in out)


@pytest.mark.asyncio
async def test_rerank_skips_call_for_single_item():
    client = _client(_reply([]))
    out = await rerank(client, "m", "q", _items("a"))
    assert [i["episode_id"] for i in out] == ["a"]
    client._post.assert_not_called()
