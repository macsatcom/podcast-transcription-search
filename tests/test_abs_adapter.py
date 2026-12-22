import re

import httpx
import pytest

from app.adapters import abs as abs_module
from app.adapters.abs import ABSSourceAdapter

BASE = "http://abs.local"


def _ep(ep_id: str, with_audio: bool = True) -> dict:
    ep = {"id": ep_id, "title": f"Title {ep_id}", "publishedAt": 1_700_000_000_000, "duration": 60}
    if with_audio:
        ep["audioFile"] = {"ino": f"ino-{ep_id}"}
    return ep


def _mock_item(httpx_mock, episodes: list[dict]) -> None:
    item = {"id": "li1", "mediaType": "podcast", "media": {"episodes": episodes}}
    httpx_mock.add_response(url=re.compile(rf"{BASE}/api/items/li1(\?.*)?$"), json=item, is_reusable=True)
    httpx_mock.add_response(url=re.compile(rf"{BASE}/api/podcasts/li1/checknew.*"), json={})


@pytest.mark.asyncio
async def test_discovery_skips_known_and_makes_no_play_calls(httpx_mock):
    _mock_item(httpx_mock, [_ep("e1"), _ep("e2"), _ep("e3")])
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        result = await adapter.discover_new("li1", known_guids={"e1", "e2"})

    assert [m.guid for m in result.episodes] == ["e3"]
    assert result.episodes[0].abs_episode_id == "e3"
    assert result.skipped == []
    assert not [r for r in httpx_mock.get_requests() if "/play" in r.url.path]


@pytest.mark.asyncio
async def test_episode_without_audio_file_is_skipped(httpx_mock):
    _mock_item(httpx_mock, [_ep("e1"), _ep("e2", with_audio=False)])
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        result = await adapter.discover_new("li1", known_guids=set())

    assert [m.guid for m in result.episodes] == ["e1"]
    assert len(result.skipped) == 1
    guid, reason = result.skipped[0]
    assert guid == "e2"
    assert reason


@pytest.fixture(autouse=True)
def audio_dir(tmp_path, monkeypatch):
    from app.config import settings

    d = tmp_path / "audio"
    monkeypatch.setattr(settings, "audio_temp_dir", str(d))
    return d


@pytest.fixture
def no_sleep(monkeypatch):
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(abs_module, "_sleep", fake_sleep)
    return delays


@pytest.mark.asyncio
async def test_fetch_audio_retries_on_503_then_succeeds(httpx_mock, no_sleep, audio_dir):
    url = f"{BASE}/api/items/li1/file/ino-e1"
    httpx_mock.add_response(url=url, status_code=503)
    httpx_mock.add_response(url=url, status_code=503)
    httpx_mock.add_response(url=url, content=b"audio")
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        data = await adapter.fetch_audio(url)
    assert data.read_bytes() == b"audio"
    assert data.parent == audio_dir
    assert len(no_sleep) == 2
    assert 2 <= no_sleep[0] < 3 and 4 <= no_sleep[1] < 5


@pytest.mark.asyncio
async def test_fetch_audio_gives_up_after_4_attempts(httpx_mock, no_sleep, audio_dir):
    url = f"{BASE}/a.mp3"
    for _ in range(4):
        httpx_mock.add_exception(httpx.ConnectError("down"), url=url)
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        with pytest.raises(httpx.ConnectError):
            await adapter.fetch_audio(url)
    assert len(no_sleep) == 3
    assert not audio_dir.exists() or list(audio_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_fetch_audio_does_not_retry_404(httpx_mock, no_sleep):
    url = f"{BASE}/a.mp3"
    httpx_mock.add_response(url=url, status_code=404)
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        with pytest.raises(httpx.HTTPStatusError):
            await adapter.fetch_audio(url)
    assert no_sleep == []


@pytest.mark.asyncio
async def test_fetch_audio_resolves_fresh_url_from_abs_ids(httpx_mock, no_sleep):
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/items/li1/play/e1",
        json={"audioTracks": [{"contentUrl": "/hls/fresh.mp3?token=x"}]},
    )
    httpx_mock.add_response(url=f"{BASE}/hls/fresh.mp3?token=x", content=b"fresh")
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        data = await adapter.fetch_audio("http://old/stale.mp3", abs_item_id="li1", abs_episode_id="e1")
    assert data.read_bytes() == b"fresh"


@pytest.mark.asyncio
async def test_fetch_audio_cap_not_retried_and_leaves_no_file(httpx_mock, no_sleep, audio_dir, monkeypatch):
    from app.utils.net import DownloadTooLargeError

    monkeypatch.setattr(abs_module, "MAX_AUDIO_BYTES", 3)
    url = f"{BASE}/a.mp3"
    httpx_mock.add_response(url=url, content=b"too big")
    async with ABSSourceAdapter(abs_url=BASE, api_key="k") as adapter:
        with pytest.raises(DownloadTooLargeError):
            await adapter.fetch_audio(url)
    assert no_sleep == []
    assert not audio_dir.exists() or list(audio_dir.iterdir()) == []
