"""GET /api/episodes/{id}/export: txt, srt, vtt and md downloads."""

import uuid
from datetime import UTC, datetime

import pytest

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.models.transcript import Transcript

SEGMENTS = [
    {"start": 1.5, "end": 4.25, "text": " Hej og velkommen.\n\nTil showet. "},
    {"start": 3661.001, "end": 3665.5, "text": "Vi taler om æbler."},
]


async def _seed(db, title='Æbler, øl & "Ål"', segments=SEGMENTS, with_transcript=True):
    podcast = Podcast(id=uuid.uuid4(), title="Dansk Pod")
    db.add(podcast)
    await db.flush()
    ep = Episode(
        id=uuid.uuid4(),
        podcast_id=podcast.id,
        guid=f"g-{uuid.uuid4()}",
        title=title,
        audio_url="https://example.com/a.mp3",
        published_at=datetime(2024, 3, 1, tzinfo=UTC),
        status="ready",
    )
    db.add(ep)
    await db.flush()
    if with_transcript:
        db.add(
            Transcript(
                episode_id=ep.id,
                full_text="Hej og velkommen. Til showet. Vi taler om æbler.",
                summary="Et afsnit om æbler.",
                timestamps_json=segments,
            )
        )
        await db.flush()
    return ep


@pytest.mark.asyncio
async def test_export_txt(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=txt")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/plain; charset=utf-8"
    assert r.text == "Hej og velkommen. Til showet. Vi taler om æbler.\n"


@pytest.mark.asyncio
async def test_export_srt(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=srt")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/x-subrip; charset=utf-8"
    assert r.text == (
        "1\n00:00:01,500 --> 00:00:04,250\nHej og velkommen.\nTil showet.\n\n"
        "2\n01:01:01,001 --> 01:01:05,500\nVi taler om æbler.\n\n"
    )


@pytest.mark.asyncio
async def test_export_vtt(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=vtt")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/vtt; charset=utf-8"
    assert r.text == (
        "WEBVTT\n\n"
        "00:00:01.500 --> 00:00:04.250\nHej og velkommen.\nTil showet.\n\n"
        "01:01:01.001 --> 01:01:05.500\nVi taler om æbler.\n\n"
    )


@pytest.mark.asyncio
async def test_export_md(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=md")
    assert r.status_code == 200
    assert r.headers["content-type"] == "text/markdown; charset=utf-8"
    assert r.text == (
        '# Æbler, øl & "Ål"\n\n'
        "Dansk Pod · 2024-03-01\n\n"
        "## Summary\n\nEt afsnit om æbler.\n\n"
        "## Transcript\n\nHej og velkommen. Til showet. Vi taler om æbler.\n"
    )


@pytest.mark.asyncio
async def test_export_filename_sanitised(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=srt")
    cd = r.headers["content-disposition"]
    assert cd == (
        'attachment; filename="AEbler_ol_Al.srt"; '
        "filename*=UTF-8''%C3%86bler%2C%20%C3%B8l%20%26%20%22%C3%85l%22.srt"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["srt", "vtt"])
@pytest.mark.parametrize("segments", [None, [], [{"start": None, "end": None, "text": "x"}]])
async def test_export_timed_without_segments_422(client, db_session, fmt, segments):
    ep = await _seed(db_session, segments=segments)
    r = await client.get(f"/api/episodes/{ep.id}/export?format={fmt}")
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_export_invalid_format_422(client, db_session):
    ep = await _seed(db_session)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=pdf")
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_export_404(client, db_session):
    r = await client.get(f"/api/episodes/{uuid.uuid4()}/export?format=txt")
    assert r.status_code == 404
    ep = await _seed(db_session, with_transcript=False)
    r = await client.get(f"/api/episodes/{ep.id}/export?format=txt")
    assert r.status_code == 404


def test_timed_segments_skips_non_finite_and_bool():
    from app.routers.api_episodes import _timed_segments

    segs = [
        {"start": float("nan"), "end": 2.0, "text": "nan"},
        {"start": 1.0, "end": float("inf"), "text": "inf"},
        {"start": True, "end": 2.0, "text": "bool"},
        {"start": 5.0, "end": 3.0, "text": "backwards"},
    ]
    assert _timed_segments(segs) == [(5.0, 5.0, "backwards")]


@pytest.mark.asyncio
async def test_export_srt_skips_bool_segment(client, db_session):
    ep = await _seed(db_session, segments=[{"start": True, "end": False, "text": "x"}, *SEGMENTS])
    r = await client.get(f"/api/episodes/{ep.id}/export?format=srt")
    assert r.status_code == 200
    assert r.text.startswith("1\n00:00:01,500 --> ")
    assert "x\n" not in r.text.split("\n\n")[0]
