import asyncio
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx


class UnsafeURLError(ValueError):
    pass


class DownloadTooLargeError(Exception):
    pass


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)]


def _is_blocked(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified


def assert_public_http_url(url: str) -> None:
    """Raise UnsafeURLError unless url is http(s) and every resolved address is public.

    Blocking (does DNS); call via asyncio.to_thread from async code.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"scheme not allowed: {parts.scheme!r}")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL has no host")
    try:
        addrs = [str(ipaddress.ip_address(host))]
    except ValueError:
        try:
            addrs = _resolve(host)
        except (socket.gaierror, UnicodeError) as e:
            raise UnsafeURLError(f"cannot resolve host: {host}") from e
    if not addrs:
        raise UnsafeURLError(f"cannot resolve host: {host}")
    for addr in addrs:
        if _is_blocked(addr):
            raise UnsafeURLError(f"host resolves to a non-public address: {host}")


async def check_request_url(request: httpx.Request) -> None:
    """httpx request event hook: re-checks every hop, including redirects."""
    await asyncio.to_thread(assert_public_http_url, str(request.url))


async def stream_to_file(client: httpx.AsyncClient, url: str, dest: Path, max_bytes: int) -> int:
    dest = Path(dest)
    written = 0
    try:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            length = response.headers.get("Content-Length")
            if length and length.isdigit() and int(length) > max_bytes:
                raise DownloadTooLargeError(f"Content-Length {length} exceeds {max_bytes} bytes")
            with open(dest, "wb") as f:
                async for chunk in response.aiter_bytes():
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadTooLargeError(f"download exceeds {max_bytes} bytes")
                    f.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return written
