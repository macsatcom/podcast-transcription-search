from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.services import costs

router = APIRouter(prefix="/api/costs", tags=["costs"])


@router.get("")
async def get_costs(months: int = Query(6, ge=1, le=36), db: AsyncSession = Depends(get_db)):
    cap = await costs.get_budget(db)
    spend = await costs.month_spend(db)
    return {
        "months": await costs.monthly_costs(db, months),
        "this_month": round(spend, 6),
        "cap": cap,
        "capped": cap is not None and spend >= cap,
    }
