import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

# Adding a status needs a migration that updates the ck_episodes_status CHECK constraint.
EPISODE_STATUSES = (
    "new",
    "downloading",
    "transcribing",
    "summarizing",
    "indexing",
    "ready",
    "error",
    "unavailable",
)


class Episode(Base):
    __tablename__ = "episodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    podcast_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("podcasts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    guid: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=True)
    audio_url: Mapped[str] = mapped_column(Text, nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="new", index=True)
    error_message: Mapped[str] = mapped_column(Text, nullable=True)
    model_used: Mapped[str] = mapped_column(Text, nullable=True)
    processing_seconds: Mapped[int] = mapped_column(Integer, nullable=True)
    cost: Mapped[float] = mapped_column(Float, nullable=True)
    # When cost was last written; spend is attributed to this month.
    cost_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    abs_item_id: Mapped[str] = mapped_column(Text, nullable=True)
    abs_episode_id: Mapped[str] = mapped_column(Text, nullable=True)
    chapter_index: Mapped[int] = mapped_column(Integer, nullable=True)
    media_type: Mapped[str] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    next_retry_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    # Set when a user removes the episode from the queue; automatic enqueue paths skip it.
    queue_hold_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    podcast = relationship("Podcast", back_populates="episodes")
    transcript = relationship("Transcript", back_populates="episode", uselist=False, cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("podcast_id", "guid", name="uq_episode_guid"),
        CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in EPISODE_STATUSES) + ")",
            name="ck_episodes_status",
        ),
    )
