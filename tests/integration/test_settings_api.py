import pytest
import pytest_asyncio

from app.models.setting import Setting


@pytest_asyncio.fixture(autouse=True)
async def _reset_secret_settings(db_session):
    for key in ("openrouter_api_key", "abs_api_key", "self_hosted_whisper_url"):
        row = await db_session.get(Setting, key)
        if row:
            await db_session.delete(row)
    await db_session.commit()
    yield


@pytest.mark.asyncio
async def test_get_settings_masks_secret_keys(client, db_session):
    db_session.add(Setting(key="openrouter_api_key", value="sk-or-secret-abcd"))
    db_session.add(Setting(key="self_hosted_whisper_url", value="http://whisper:9000"))
    await db_session.commit()

    resp = await client.get("/api/settings")
    assert resp.status_code == 200
    data = resp.json()
    assert data["openrouter_api_key"] == {"value": "", "is_set": True, "hint": "…abcd"}
    assert data["abs_api_key"] == {"value": "", "is_set": False, "hint": ""}
    assert data["self_hosted_whisper_url"] == "http://whisper:9000"
    assert "sk-or-secret" not in resp.text


@pytest.mark.asyncio
async def test_put_empty_or_hint_secret_preserves_stored_value(client, db_session):
    db_session.add(Setting(key="abs_api_key", value="abs-secret-wxyz"))
    await db_session.commit()

    for value in ("", "…wxyz", "••••wxyz"):
        resp = await client.put("/api/settings", json={"abs_api_key": value})
        assert resp.status_code == 200

    db_session.expire_all()
    row = await db_session.get(Setting, "abs_api_key")
    assert row.value == "abs-secret-wxyz"

    resp = await client.put("/api/settings", json={"abs_api_key": "new-secret"})
    assert resp.status_code == 200
    db_session.expire_all()
    row = await db_session.get(Setting, "abs_api_key")
    assert row.value == "new-secret"


@pytest.mark.asyncio
async def test_cross_origin_post_is_rejected(client):
    resp = await client.put(
        "/api/settings",
        json={"self_hosted_whisper_url": "http://evil"},
        headers={"Origin": "http://evil.example"},
    )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_same_origin_and_missing_origin_allowed(client):
    resp = await client.put(
        "/api/settings",
        json={"self_hosted_whisper_url": "http://a"},
        headers={"Origin": "http://test"},
    )
    assert resp.status_code == 200
    resp = await client.put("/api/settings", json={"self_hosted_whisper_url": "http://b"})
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_null_origin_is_rejected(client):
    resp = await client.put("/api/settings", json={"self_hosted_whisper_url": "http://x"}, headers={"Origin": "null"})
    assert resp.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["patch", "delete"])
async def test_cross_origin_patch_and_delete_rejected(client, method):
    resp = await getattr(client, method)(
        "/api/portals/00000000-0000-0000-0000-000000000001", headers={"Origin": "http://evil.example"}
    )
    assert resp.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["1536", "abc"])
async def test_embedding_dimensions_rejects_unsupported(client, value):
    resp = await client.put("/api/settings", json={"embedding_dimensions": value})
    assert resp.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["2048", "3072", ""])
async def test_embedding_dimensions_accepts_supported(client, db_session, value, monkeypatch):
    monkeypatch.setattr("app.services.reembed.trigger_reembed", _fake_trigger([]))
    resp = await client.put("/api/settings", json={"embedding_dimensions": value})
    assert resp.status_code == 200
    for key in ("embedding_dimensions", "embedding_previous_model", "embedding_previous_dimensions"):
        row = await db_session.get(Setting, key)
        if row:
            await db_session.delete(row)
    await db_session.commit()


def _fake_trigger(calls):
    async def trigger(target_model):
        calls.append(target_model)
        return {"started": True, "target_model": target_model}

    return trigger


@pytest.mark.asyncio
async def test_embedding_dimensions_change_triggers_reembed_under_configured_model(client, db_session, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr("app.services.reembed.trigger_reembed", _fake_trigger(calls))
    db_session.add(Setting(key="embedding_model", value="qwen/qwen3-embedding-8b"))
    await db_session.commit()
    try:
        # qwen defaults to 2048, so an explicit "2048" is effectively unchanged.
        resp = await client.put("/api/settings", json={"embedding_dimensions": "2048"})
        assert "reembed" not in resp.json()
        resp = await client.put("/api/settings", json={"embedding_dimensions": "3072"})
        assert resp.json()["reembed"]["started"] is True
        resp = await client.put("/api/settings", json={"embedding_dimensions": "3072"})
        assert "reembed" not in resp.json()
        assert calls == ["qwen/qwen3-embedding-8b"]
    finally:
        for key in (
            "embedding_model",
            "embedding_dimensions",
            "embedding_previous_model",
            "embedding_previous_dimensions",
        ):
            row = await db_session.get(Setting, key)
            if row:
                await db_session.delete(row)
        await db_session.commit()


@pytest.mark.asyncio
async def test_models_lists_embedding_models_from_embeddings_endpoint(client, db_session, httpx_mock):
    # OpenRouter lists embedding models only at /embeddings/models, not /models.
    db_session.add(Setting(key="openrouter_api_key", value="sk-or-test"))
    await db_session.commit()
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/models?output_modalities=transcription", json={"data": []}
    )
    httpx_mock.add_response(url="https://openrouter.ai/api/v1/models", json={"data": [{"id": "openai/gpt-x"}]})
    httpx_mock.add_response(
        url="https://openrouter.ai/api/v1/embeddings/models",
        json={"data": [{"id": "google/gemini-embedding-2"}, {"id": "mongodb/voyage-4"}]},
    )

    resp = await client.get("/api/settings/models")

    assert resp.status_code == 200
    emb = resp.json()["embedding"]
    assert "google/gemini-embedding-2" in emb
    assert "mongodb/voyage-4" in emb
    assert "openai/text-embedding-3-large" in emb
