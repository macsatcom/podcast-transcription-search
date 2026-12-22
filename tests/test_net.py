import socket

import httpx
import pytest

from app.adapters import RSSSourceAdapter
from app.utils import net
from app.utils.net import DownloadTooLargeError, UnsafeURLError, assert_public_http_url, stream_to_file


def _fake_resolver(mapping):
    def resolve(host):
        if host not in mapping:
            raise socket.gaierror("unknown host")
        return mapping[host]

    return resolve


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "http://127.0.0.1/x",
        "http://10.0.0.5/feed",
        "http://192.168.1.2/feed",
        "http://169.254.169.254/latest",
        "http://[::1]/x",
        "http://0.0.0.0/x",
        "http:///nohost",
    ],
)
def test_unsafe_urls_rejected(url):
    with pytest.raises(UnsafeURLError):
        assert_public_http_url(url)


def test_public_ip_allowed():
    assert_public_http_url("https://93.184.216.34/feed.xml")


def test_hostname_resolving_to_private_rejected(monkeypatch):
    monkeypatch.setattr(net, "_resolve", _fake_resolver({"evil.example": ["93.184.216.34", "10.1.2.3"]}))
    with pytest.raises(UnsafeURLError):
        assert_public_http_url("http://evil.example/feed")


def test_hostname_resolving_to_public_allowed(monkeypatch):
    monkeypatch.setattr(net, "_resolve", _fake_resolver({"good.example": ["93.184.216.34"]}))
    assert_public_http_url("http://good.example/feed")


def test_unresolvable_host_rejected(monkeypatch):
    monkeypatch.setattr(net, "_resolve", _fake_resolver({}))
    with pytest.raises(UnsafeURLError):
        assert_public_http_url("http://nowhere.example/feed")


async def test_stream_to_file_enforces_cap(httpx_mock, tmp_path):
    httpx_mock.add_response(url="https://93.184.216.34/big", content=b"x" * 2048)
    dest = tmp_path / "out.bin"
    async with httpx.AsyncClient() as client:
        with pytest.raises(DownloadTooLargeError):
            await stream_to_file(client, "https://93.184.216.34/big", dest, max_bytes=1024)
    assert not dest.exists()


async def test_stream_to_file_rejects_large_content_length(httpx_mock, tmp_path):
    httpx_mock.add_response(url="https://93.184.216.34/big", content=b"x" * 10, headers={"Content-Length": "999999"})
    dest = tmp_path / "out.bin"
    async with httpx.AsyncClient() as client:
        with pytest.raises(DownloadTooLargeError):
            await stream_to_file(client, "https://93.184.216.34/big", dest, max_bytes=1024)
    assert not dest.exists()


async def test_stream_to_file_writes_body(httpx_mock, tmp_path):
    httpx_mock.add_response(url="https://93.184.216.34/ok", content=b"hello")
    dest = tmp_path / "out.bin"
    async with httpx.AsyncClient() as client:
        n = await stream_to_file(client, "https://93.184.216.34/ok", dest, max_bytes=1024)
    assert n == 5
    assert dest.read_bytes() == b"hello"


async def test_rss_discover_rejects_private_feed_url():
    with pytest.raises(UnsafeURLError):
        await RSSSourceAdapter().discover_new("http://127.0.0.1/feed.xml")


async def test_rss_discover_refuses_redirect_to_loopback(httpx_mock):
    httpx_mock.add_response(
        url="https://93.184.216.34/feed.xml", status_code=302, headers={"Location": "http://127.0.0.1/admin"}
    )
    with pytest.raises(UnsafeURLError):
        await RSSSourceAdapter().discover_new("https://93.184.216.34/feed.xml")


async def test_rss_discover_enforces_feed_cap(httpx_mock, monkeypatch):
    monkeypatch.setattr("app.adapters.rss.MAX_FEED_BYTES", 100)
    httpx_mock.add_response(url="https://93.184.216.34/feed.xml", content=b"<rss>" + b"x" * 500)
    with pytest.raises(DownloadTooLargeError):
        await RSSSourceAdapter().discover_new("https://93.184.216.34/feed.xml")


async def test_rss_fetch_audio_rejects_private_url():
    with pytest.raises(UnsafeURLError):
        await RSSSourceAdapter().fetch_audio("http://10.0.0.5/a.mp3")


async def test_rss_fetch_audio_refuses_redirect_to_loopback(httpx_mock):
    httpx_mock.add_response(
        url="https://93.184.216.34/a.mp3", status_code=302, headers={"Location": "http://127.0.0.1/secret"}
    )
    with pytest.raises(UnsafeURLError):
        await RSSSourceAdapter().fetch_audio("https://93.184.216.34/a.mp3")


async def test_rss_fetch_audio_enforces_cap(httpx_mock, monkeypatch):
    monkeypatch.setattr("app.adapters.rss.MAX_AUDIO_BYTES", 100)
    httpx_mock.add_response(url="https://93.184.216.34/a.mp3", content=b"x" * 500)
    with pytest.raises(DownloadTooLargeError):
        await RSSSourceAdapter().fetch_audio("https://93.184.216.34/a.mp3")


@pytest.mark.parametrize(
    "url",
    ["http://100.64.1.1/x", "http://[::ffff:127.0.0.1]/x", "http://[64:ff9b::7f00:1]/x", "http://[2002:7f00:1::]/x"],
)
def test_non_global_ranges_rejected(url):
    with pytest.raises(UnsafeURLError):
        assert_public_http_url(url)


def test_decimal_host_resolving_to_loopback_rejected(monkeypatch):
    monkeypatch.setattr(net, "_resolve", _fake_resolver({"2130706433": ["127.0.0.1"]}))
    with pytest.raises(UnsafeURLError):
        assert_public_http_url("http://2130706433/x")


async def test_rss_fetch_audio_streams_to_temp_file(httpx_mock, monkeypatch, tmp_path):
    from app.config import settings

    monkeypatch.setattr(settings, "audio_temp_dir", str(tmp_path / "audio"))
    httpx_mock.add_response(url="https://93.184.216.34/a.mp3", content=b"abc")
    first = await RSSSourceAdapter().fetch_audio("https://93.184.216.34/a.mp3")
    httpx_mock.add_response(url="https://93.184.216.34/a.mp3", content=b"abc")
    second = await RSSSourceAdapter().fetch_audio("https://93.184.216.34/a.mp3")
    assert first.read_bytes() == b"abc"
    assert first.parent == tmp_path / "audio"
    assert first != second
