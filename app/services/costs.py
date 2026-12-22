"""Monthly spend and the budget cap.

Spend is attributed by `Episode.cost_at` (UTC calendar month), the time the
episode's cost was last written. Cost is written after every paid stage, so
runs that fail midway still count.
"""

from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.episode import Episode
from app.models.podcast import Podcast
from app.services import setting_keys
from app.services.settings_service import SettingsService


def month_start(now: datetime | None = None, months_back: int = 0) -> datetime:
    now = now or datetime.now(UTC)
    index = now.year * 12 + now.month - 1 - months_back
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


async def get_budget(session: AsyncSession) -> float | None:
    """The monthly cap in USD, or None when unset/0 (no cap)."""
    cap = await SettingsService(session).get_float(setting_keys.MONTHLY_BUDGET_USD, 0.0)
    return cap if cap > 0 else None


async def month_spend(session: AsyncSession, now: datetime | None = None) -> float:
    result = await session.execute(
        select(func.coalesce(func.sum(Episode.cost), 0.0)).where(Episode.cost_at >= month_start(now))
    )
    return float(result.scalar_one())


async def budget_reached(session: AsyncSession) -> bool:
    cap = await get_budget(session)
    return cap is not None and await month_spend(session) >= cap


async def monthly_costs(session: AsyncSession, months: int, now: datetime | None = None) -> list[dict]:
    """Newest month first. by_model groups on `Episode.model_used` (the transcription model);
    the whole episode cost, including summary and embedding, is attributed to it."""
    start = month_start(now, months - 1)
    month = func.date_trunc("month", func.timezone("UTC", Episode.cost_at)).label("month")
    base = select(month, func.sum(Episode.cost)).where(Episode.cost_at >= start, Episode.cost.is_not(None))

    rows: dict[str, dict] = {}
    for i in range(months):
        key = month_start(now, i).strftime("%Y-%m")
        rows[key] = {"month": key, "total": 0.0, "by_podcast": [], "by_model": []}

    by_podcast = await session.execute(
        base.add_columns(Podcast.id, Podcast.title)
        .join(Podcast, Podcast.id == Episode.podcast_id)
        .group_by(month, Podcast.id, Podcast.title)
        .order_by(func.sum(Episode.cost).desc())
    )
    for m, amount, pid, title in by_podcast.all():
        row = rows.get(m.strftime("%Y-%m"))
        if row is not None:
            row["by_podcast"].append({"podcast_id": str(pid), "title": title, "amount": round(amount, 6)})
            row["total"] += amount

    by_model = await session.execute(
        base.add_columns(Episode.model_used).group_by(month, Episode.model_used).order_by(func.sum(Episode.cost).desc())
    )
    for m, amount, model in by_model.all():
        row = rows.get(m.strftime("%Y-%m"))
        if row is not None:
            row["by_model"].append({"model": model or "unknown", "amount": round(amount, 6)})

    for row in rows.values():
        row["total"] = round(row["total"], 6)
    return list(rows.values())


async def ensure_budget_available(session: AsyncSession) -> None:
    """Refuse a manual run at the cap so the click isn't silently dropped by the queue."""
    if await budget_reached(session):
        raise HTTPException(
            status_code=409,
            detail="Monthly budget reached: processing paused. Raise or clear the budget in settings.",
        )
