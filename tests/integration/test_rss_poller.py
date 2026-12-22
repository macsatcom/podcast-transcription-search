from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import delete, select, update

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.source_config import SourceConfig
from app.services import sync
from app.utils import net

FEED_URL = "https://example.com/feed.xml"


@pytest.fixture
async def rss_source(db_session, monkeypatch):
    monkeypatch.setattr(net, "_resolve", lambda host: ["93.184.216.34"])
    await db_session.execute(update(SourceConfig).values(enabled=False))
    podcast = Podcast(title="RSS poller test", auto_process=False)
    db_session.add(podcast)
    await db_session.flush()
    cfg = SourceConfig(podcast_id=podcast.id, source_type="rss", url=FEED_URL)
    db_session.add(cfg)
    await db_session.commit()
    pid = podcast.id
    yield cfg
    await db_session.rollback()
    await db_session.execute(delete(Episode).where(Episode.podcast_id == pid))
    await db_session.execute(delete(SourceConfig).where(SourceConfig.podcast_id == pid))
    await db_session.execute(delete(Podcast).where(Podcast.id == pid))
    await db_session.commit()


def _feed(*guids: str) -> str:
    items = "".join(
        f"<item><title>{g}</title><guid>{g}</guid>"
        f'<enclosure url="https://example.com/{g}.mp3" type="audio/mpeg" length="1"/></item>'
        for g in guids
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>{items}</channel></rss>'


async def _guids(db_session, pid) -> list[str]:
    db_session.expire_all()
    rows = await db_session.execute(select(Episode.guid).where(Episode.podcast_id == pid))
    return sorted(rows.scalars())


async def test_real_feed_inserts_new_and_skips_known(db_session, rss_source, httpx_mock):
    source_id, pid = rss_source.id, rss_source.podcast_id
    feed = {"body": _feed("ep-1", "ep-2")}
    httpx_mock.add_callback(lambda request: httpx.Response(200, text=feed["body"]), url=FEED_URL, is_reusable=True)
    first = await sync.sync_source(source_id)
    assert (first.status, first.new) == ("ok", 2)
    assert await _guids(db_session, pid) == ["ep-1", "ep-2"]

    feed["body"] = _feed("ep-1", "ep-2", "ep-3")
    second = await sync.sync_source(source_id)
    assert (second.status, second.new) == ("ok", 1)
    assert await _guids(db_session, pid) == ["ep-1", "ep-2", "ep-3"]


async def test_valid_empty_feed_is_ok(db_session, rss_source, httpx_mock):
    httpx_mock.add_response(url=FEED_URL, text=_feed())
    result = await sync.sync_source(rss_source.id)
    assert (result.status, result.new) == ("ok", 0)
    cfg = await _reload(db_session, rss_source)
    assert cfg.consecutive_failures == 0


async def _reload(db_session, cfg) -> SourceConfig:
    cfg_id = cfg.id
    db_session.expire_all()
    return await db_session.get(SourceConfig, cfg_id)


async def test_malformed_feed_records_last_error_and_backoff(db_session, rss_source, httpx_mock):
    httpx_mock.add_response(url=FEED_URL, text="<html><body>not a feed <<<")

    before = datetime.now(UTC)
    result = await sync.sync_source(rss_source.id)

    assert result.status == "error"
    cfg = await _reload(db_session, rss_source)
    assert cfg.last_error
    assert cfg.consecutive_failures == 1
    assert cfg.next_retry_at is not None and cfg.next_retry_at > before
