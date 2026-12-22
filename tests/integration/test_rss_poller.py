from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, update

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
