import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.config import settings


def new_audio_temp_path() -> Path:
    """Unique path in settings.audio_temp_dir (created on demand); the caller deletes the file."""
    directory = Path(settings.audio_temp_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{uuid.uuid4().hex}.audio"


@dataclass
class EpisodeMetadata:
    guid: str
    title: str
    description: str | None
    audio_url: str
    duration_seconds: int | None
    published_at: datetime | None
    cover_url: str | None
    abs_item_id: str | None = None
    abs_episode_id: str | None = None
    chapter_index: int | None = None
    media_type: str = "podcast"


class BaseSourceAdapter(ABC):
    @abstractmethod
    async def discover_new(self, url: str) -> list[EpisodeMetadata]: ...

    @abstractmethod
    async def fetch_audio(self, audio_url: str) -> Path: ...
