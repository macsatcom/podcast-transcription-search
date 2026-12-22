import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import delete

from app.adapters.rss import RSSSourceAdapter
from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.setting import Setting
from app.services import costs, queue_manager, setting_keys
from app.services.queue_manager import EpisodeQueue

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)


@pytest.fixture
async def podcasts(db_session):
    a, b = Podcast(title="Cost A", auto_process=False), Podcast(title="Cost B", auto_process=False)
    db_session.add_all([a, b])
    await db_session.commit()
    ids = [a.id, b.id]
    yield a, b
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id.in_(ids)))
    await db_session.execute(delete(Podcast).where(Podcast.id.in_(ids)))
    await db_session.execute(delete(Setting).where(Setting.key == setting_keys.MONTHLY_BUDGET_USD))
    await db_session.commit()


async def _ep(db_session, podcast, guid, **kw) -> Episode:
    ep = Episode(podcast_id=podcast.id, guid=guid, title=guid, audio_url=f"https://example.com/{guid}.mp3", **kw)
    db_session.add(ep)
    await db_session.commit()
    return ep


async def _set_budget(db_session, value: str):
    db_session.add(Setting(key=setting_keys.MONTHLY_BUDGET_USD, value=value))
    await db_session.commit()


async def _reload(db_session, ep) -> Episode:
    ep_id = ep.id
    db_session.expire_all()
    return await db_session.get(Episode, ep_id)


def _mine(row, podcasts):
    titles = {p.title for p in podcasts}
    return {p["title"]: p["amount"] for p in row["by_podcast"] if p["title"] in titles}


async def test_monthly_costs_groups_by_month_and_podcast(db_session, podcasts):
    a, b = podcasts
    await _ep(db_session, a, "a1", cost=1.0, cost_at=datetime(2026, 12, 2, tzinfo=UTC), model_used="m1")
    await _ep(db_session, a, "a2", cost=0.5, cost_at=datetime(2026, 12, 20, tzinfo=UTC), model_used="m1")
    await _ep(db_session, b, "b1", cost=2.0, cost_at=datetime(2026, 12, 3, tzinfo=UTC), model_used="m2")
    await _ep(db_session, b, "b2", cost=4.0, cost_at=datetime(2026, 10, 31, 23, tzinfo=UTC), model_used="m2")
    await _ep(db_session, a, "old", cost=9.0, cost_at=datetime(2026, 1, 1, tzinfo=UTC))

    rows = await costs.monthly_costs(db_session, 3, now=NOW)

    assert [r["month"] for r in rows] == ["2026-12", "2026-11", "2026-10"]
    assert _mine(rows[0], podcasts) == {"Cost A": 1.5, "Cost B": 2.0}
    assert _mine(rows[1], podcasts) == {}
    assert _mine(rows[2], podcasts) == {"Cost B": 4.0}
    models = {m["model"]: m["amount"] for m in rows[0]["by_model"]}
    assert models["m1"] >= 1.5 and models["m2"] >= 2.0
    assert rows[0]["total"] >= 3.5


def test_month_start_rolls_over_years():
    assert costs.month_start(datetime(2026, 2, 10, tzinfo=UTC), 3) == datetime(2025, 11, 1, tzinfo=UTC)


async def _run_worker(q: EpisodeQueue, ids, force=False):
    q._running = True
    task = asyncio.create_task(q._worker(0))
    await q.enqueue_episodes(ids, force=force)
    for _ in range(100):
        await asyncio.sleep(0.05)
        if q._queue.empty() and not q._currently_processing:
            break
    q._running = False
    await task


async def test_queue_holds_new_episode_at_cap(db_session, podcasts, monkeypatch):
    a, _ = podcasts
    await _ep(db_session, a, "spent", status="ready", cost=5.0, cost_at=datetime.now(UTC))
    held = await _ep(db_session, a, "held")
    await _set_budget(db_session, "0.01")
    calls = []

    async def fake_process(eid):
        calls.append(eid)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    await _run_worker(q, [str(held.id)])

    assert calls == []
    assert (await _reload(db_session, held)).status == "new"
    assert q.get_queued_ids() == [] and q._currently_processing == {}


async def test_cap_skip_keeps_retry_budget(db_session, podcasts, monkeypatch):
    a, _ = podcasts
    await _ep(db_session, a, "spent", status="ready", cost=5.0, cost_at=datetime.now(UTC))
    err = await _ep(
        db_session,
        a,
        "err",
        status="error",
        error_message="download: 503",
        retry_count=1,
        next_retry_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    await _set_budget(db_session, "1")

    async def fake_process(eid):
        raise AssertionError("must not run")

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    q = EpisodeQueue()
    await _run_worker(q, [str(err.id)])
    await _run_worker(q, [str(err.id)], force=True)  # forced flag also respected
    err = await _reload(db_session, err)
    assert (err.status, err.retry_count) == ("error", 1)


async def test_no_cap_runs(db_session, podcasts, monkeypatch):
    a, _ = podcasts
    ep = await _ep(db_session, a, "free")
    await _set_budget(db_session, "0")
    calls = []

    async def fake_process(eid):
        calls.append(eid)

    monkeypatch.setattr(queue_manager, "process_episode", fake_process)
    await _run_worker(EpisodeQueue(), [str(ep.id)])
    assert calls == [str(ep.id)]


async def test_manual_process_refused_at_cap(client, db_session, podcasts, monkeypatch):
    a, _ = podcasts
    await _ep(db_session, a, "spent", status="ready", cost=5.0, cost_at=datetime.now(UTC))
    ep = await _ep(db_session, a, "manual")
    await _set_budget(db_session, "1")
    for method, path, body in [
        ("post", f"/api/episodes/{ep.id}/process", None),
        ("post", "/api/episodes/process-batch", {"ids": [str(ep.id)]}),
        ("post", "/api/episodes/process-all-pending", None),
    ]:
        r = await client.request(method, path, json=body)
        assert r.status_code == 409, path
        assert "budget" in r.json()["detail"].lower()


async def test_costs_endpoint_reports_cap(client, db_session, podcasts):
    a, _ = podcasts
    await _ep(db_session, a, "spent", status="ready", cost=5.0, cost_at=datetime.now(UTC))
    await _set_budget(db_session, "1")
    r = await client.get("/api/costs", params={"months": 2})
    assert r.status_code == 200
    data = r.json()
    assert len(data["months"]) == 2
    assert data["cap"] == 1.0 and data["capped"] is True
    assert data["this_month"] >= 5.0


async def test_budget_setting_validated(client):
    r = await client.put("/api/settings", json={setting_keys.MONTHLY_BUDGET_USD: "-3"})
    assert r.status_code == 422
    r = await client.put("/api/settings", json={setting_keys.MONTHLY_BUDGET_USD: "abc"})
    assert r.status_code == 422


async def test_pipeline_adds_embed_cost_and_keeps_failed_run_cost(db_session, podcasts, monkeypatch, tmp_path):
    from app.services import pipeline

    a, _ = podcasts
    ok = await _ep(db_session, a, "ok")
    bad = await _ep(db_session, a, "bad")
    ok_id, bad_id = ok.id, bad.id
    audio = tmp_path / "a.audio"
    audio.write_bytes(b"audio")

    async def fetch(self, url):
        return audio

    async def transcribe(session, audio):
        return "", [], "test-model", 0.25

    async def summarize(session, text, language):
        return "summary", 0.5

    async def embed(session, texts):
        return "test-embed", [], 0.125

    monkeypatch.setattr(RSSSourceAdapter, "fetch_audio", fetch)
    monkeypatch.setattr(pipeline, "transcribe_audio", transcribe)
    monkeypatch.setattr(pipeline, "generate_summary", summarize)
    monkeypatch.setattr(pipeline, "embed_chunks", embed)
    await pipeline.process_episode(ok_id)
    db_session.expire_all()
    ok = await db_session.get(Episode, ok_id)
    assert ok.status == "ready"
    assert ok.cost == pytest.approx(0.875)
    assert ok.cost_at is not None

    async def summarize_fails(session, text, language):
        raise ValueError("boom")

    monkeypatch.setattr(pipeline, "generate_summary", summarize_fails)
    await pipeline.process_episode(bad_id)
    db_session.expire_all()
    bad = await db_session.get(Episode, bad_id)
    assert bad.status == "error"
    assert bad.cost == pytest.approx(0.25)
    assert bad.cost_at is not None
