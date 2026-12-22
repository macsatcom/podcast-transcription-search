import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, field_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.podcast import Podcast
from app.models.saved_search import SavedSearch

router = APIRouter(prefix="/api/saved-searches", tags=["saved-searches"])

MAX_SAVED_SEARCHES = 50


class CreateSavedSearch(BaseModel):
    query: str
    mode: Literal["fts", "semantic", "auto"] = "fts"
    podcast_ids: list[uuid.UUID] = []

    @field_validator("query")
    @classmethod
    def _query(cls, v: str) -> str:
        v = v.strip()
        if not v or len(v) > 500:
            raise ValueError("query must be 1-500 characters")
        return v


def _out(s: SavedSearch) -> dict:
    created: datetime | None = s.created_at
    return {
        "id": str(s.id),
        "query": s.query,
        "mode": s.mode,
        "podcast_ids": s.podcast_ids,
        "created_at": created.isoformat() if created else None,
    }


@router.get("")
async def list_saved_searches(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(SavedSearch).order_by(SavedSearch.created_at))).scalars().all()
    return [_out(s) for s in rows]


@router.post("", status_code=201)
async def create_saved_search(body: CreateSavedSearch, db: AsyncSession = Depends(get_db)):
    if (await db.scalar(select(func.count()).select_from(SavedSearch))) >= MAX_SAVED_SEARCHES:
        raise HTTPException(409, f"At most {MAX_SAVED_SEARCHES} saved searches")
    ids = list(dict.fromkeys(body.podcast_ids))
    if ids:
        found = set((await db.execute(select(Podcast.id).where(Podcast.id.in_(ids)))).scalars())
        if missing := [str(i) for i in ids if i not in found]:
            raise HTTPException(422, f"Unknown podcast ids: {', '.join(missing)}")
    s = SavedSearch(query=body.query, mode=body.mode, podcast_ids=[str(i) for i in ids])
    db.add(s)
    await db.commit()
    await db.refresh(s)
    return _out(s)


@router.delete("/{search_id}", status_code=204)
async def delete_saved_search(search_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    s = await db.get(SavedSearch, search_id)
    if s is None:
        raise HTTPException(404, "Saved search not found")
    await db.delete(s)
    await db.commit()
    return Response(status_code=204)
