"""Monthly spend and the budget cap.

Spend comes from the append-only `cost_events` ledger (one row per paid stage),
grouped by UTC calendar month of `created_at`. Rows are committed as each stage
returns, so failed runs count, and episode resets never remove them.
`Episode.cost`/`cost_at` are display-only.
"""

from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.cost_event import CostEvent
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
        select(func.coalesce(func.sum(CostEvent.amount), 0.0)).where(CostEvent.created_at >= month_start(now))
    )
    return float(result.scalar_one())


async def budget_reached(session: AsyncSession) -> bool:
    cap = await get_budget(session)
    return cap is not None and await month_spend(session) >= cap


async def monthly_costs(session: AsyncSession, months: int, now: datetime | None = None) -> list[dict]:
    """Newest month first, from the cost_events ledger."""
    month = func.date_trunc("month", func.timezone("UTC", CostEvent.created_at)).label("month")
    amount = func.sum(CostEvent.amount)
    base = select(month, amount).where(CostEvent.created_at >= month_start(now, months - 1))

    rows: dict[str, dict] = {}
    for i in range(months):
        key = month_start(now, i).strftime("%Y-%m")
        rows[key] = {"month": key, "total": 0.0, "by_podcast": [], "by_model": []}

    by_podcast = await session.execute(
        base.add_columns(CostEvent.podcast_id, Podcast.title)
        .outerjoin(Podcast, Podcast.id == CostEvent.podcast_id)
        .group_by(month, CostEvent.podcast_id, Podcast.title)
        .order_by(amount.desc())
    )
    for m, total, pid, title in by_podcast.all():
        row = rows.get(m.strftime("%Y-%m"))
        if row is not None:
            row["by_podcast"].append(
                {"podcast_id": str(pid) if pid else None, "title": title or "(deleted)", "amount": round(total, 6)}
            )
            row["total"] += total

    by_model = await session.execute(
        base.add_columns(CostEvent.model).group_by(month, CostEvent.model).order_by(amount.desc())
    )
    for m, total, model in by_model.all():
        row = rows.get(m.strftime("%Y-%m"))
        if row is not None:
            row["by_model"].append({"model": model or "unknown", "amount": round(total, 6)})

    for row in rows.values():
        row["total"] = round(row["total"], 6)
    return list(rows.values())


async def ensure_budget_available(session: AsyncSession) -> None:
    """Refuse a manual run at the cap so the click isn't silently dropped by the queue."""
    if await budget_reached(session):
        raise HTTPException(
            status_code=409,
            detail="Monthly budget reached: processing paused. Raise or clear the budget in settings, "
            "then queue manual items again.",
        )
