import random
import uuid

import pytest_asyncio

from app.config import settings
from app.models.portal import Portal

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest_asyncio.fixture
async def portal(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "portal_images_dir", str(tmp_path))
    p = Portal(
        id=uuid.uuid4(),
        title="Upload Portal",
        slug=f"u-{uuid.uuid4().hex[:8]}",
        port=random.randint(20000, 60000),
        podcast_ids=[],
    )
    db_session.add(p)
    await db_session.flush()
    return p


def _upload(client, portal, name, data, image_type="background"):
    return client.post(
        f"/api/portals/{portal.id}/upload-image",
        params={"image_type": image_type},
        files={"file": (name, data, "application/octet-stream")},
    )


async def test_upload_rejects_svg(client, portal):
    r = await _upload(client, portal, "x.svg", b"<svg onload=alert(1)></svg>")
    assert r.status_code == 422


async def test_upload_rejects_bad_image_type(client, portal):
    r = await _upload(client, portal, "x.png", PNG, image_type="../x")
    assert r.status_code == 422


async def test_upload_rejects_fake_png(client, portal):
    r = await _upload(client, portal, "x.png", b"<html><script>alert(1)</script></html>")
    assert r.status_code == 422


async def test_upload_rejects_too_large(client, portal):
    r = await _upload(client, portal, "x.png", PNG + b"\x00" * (5 * 1024 * 1024))
    assert r.status_code == 413


async def test_upload_accepts_png(client, portal, tmp_path):
    r = await _upload(client, portal, "x.PNG", PNG, image_type="secondary")
    assert r.status_code == 200
    assert r.json()["path"] == f"/static/portal_images/{portal.slug}-secondary.png"
    assert (tmp_path / f"{portal.slug}-secondary.png").read_bytes() == PNG


async def test_upload_accepts_webp_and_jpeg(client, portal):
    webp = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 16
    assert (await _upload(client, portal, "a.webp", webp)).status_code == 200
    assert (await _upload(client, portal, "a.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 16)).status_code == 200


async def test_upload_accepts_jpeg_extension(client, portal, tmp_path):
    r = await _upload(client, portal, "a.jpeg", b"\xff\xd8\xff\xe0" + b"\x00" * 16)
    assert r.status_code == 200
