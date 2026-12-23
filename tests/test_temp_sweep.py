import os
import time

import pytest

from app.config import settings
from app.services import temp_sweep


@pytest.fixture
def audio_dir(tmp_path, monkeypatch):
    d = tmp_path / "audio"
    d.mkdir()
    monkeypatch.setattr(settings, "audio_temp_dir", str(d))
    return d


def test_startup_sweep_removes_all_regular_files(audio_dir, tmp_path):
    (audio_dir / "a.mp3").write_bytes(b"x" * 10)
    (audio_dir / "b.wav").write_bytes(b"y" * 5)
    sub = audio_dir / "sub"
    sub.mkdir()
    (sub / "keep.wav").write_bytes(b"z")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"o")
    (audio_dir / "link").symlink_to(outside)

    files, size = temp_sweep.sweep_audio_temp()

    assert (files, size) == (2, 15)
    assert sorted(p.name for p in audio_dir.iterdir()) == ["link", "sub"]
    assert (sub / "keep.wav").exists()
    assert outside.exists()
    assert audio_dir.is_dir()


def test_periodic_sweep_removes_old_keeps_fresh(audio_dir):
    old = audio_dir / "old.wav"
    fresh = audio_dir / "fresh.wav"
    old.write_bytes(b"o")
    fresh.write_bytes(b"f")
    past = time.time() - temp_sweep.MAX_TEMP_AGE_SECONDS - 60
    os.utime(old, (past, past))

    files, _ = temp_sweep.sweep_audio_temp(max_age_seconds=temp_sweep.MAX_TEMP_AGE_SECONDS)

    assert files == 1
    assert not old.exists()
    assert fresh.exists()


@pytest.mark.parametrize("bad", ["", "/"])
def test_sweep_refuses_unsafe_dir(monkeypatch, bad):
    monkeypatch.setattr(settings, "audio_temp_dir", bad)
    assert temp_sweep.sweep_audio_temp() == (0, 0)


def test_max_age_covers_stage_timeouts():
    from app.services.pipeline import STAGE_TIMEOUTS

    assert temp_sweep.MAX_TEMP_AGE_SECONDS == sum(STAGE_TIMEOUTS.values()) + 600


def test_ensure_audio_temp_dir_keeps_writable_dir(audio_dir):
    assert temp_sweep.ensure_audio_temp_dir() == str(audio_dir)
    assert settings.audio_temp_dir == str(audio_dir)


def test_ensure_audio_temp_dir_falls_back_when_not_writable(audio_dir, tmp_path, monkeypatch):
    # e.g. a root-owned bind mount while the container runs as a non-root user
    audio_dir.chmod(0o500)
    if os.access(audio_dir, os.W_OK):
        pytest.skip("running as root; permissions are not enforced")
    monkeypatch.setattr(temp_sweep.tempfile, "gettempdir", lambda: str(tmp_path))
    try:
        resolved = temp_sweep.ensure_audio_temp_dir()
    finally:
        audio_dir.chmod(0o700)
    assert resolved == str(tmp_path / "podcast-audio")
    assert settings.audio_temp_dir == resolved
    assert os.access(resolved, os.W_OK)
