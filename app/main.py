import asyncio
import logging
import os
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlsplit

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text

from app import auth
from app.config import settings
from app.database import async_session, engine
from app.logging_config import setup_logging
from app.models.portal import Portal
from app.portal_manager import portal_manager
from app.routers import (
    api_abs,
    api_backup,
    api_costs,
    api_episodes,
    api_insights,
    api_podcasts,
    api_portals,
    api_queue,
    api_saved_searches,
    api_search,
    api_settings,
    api_sync,
    auth_ui,
    health,
    ui,
)
from app.services import notify
from app.services.clustering import run_clustering
from app.services.collation import repair_collation_mismatch_safely
from app.services.queue_manager import episode_queue
from app.services.sync import sync_due_sources
from app.services.temp_sweep import (
    ensure_audio_temp_dir,
    sweep_audio_temp,
    sweep_stale_audio_temp,
)

setup_logging(log_dir=settings.log_dir)
logger = logging.getLogger(__name__)

scheduler = AsyncIOScheduler()


async def _run_alembic_upgrade() -> None:
    """Run ``alembic upgrade head`` programmatically.

    Alembic's CLI is sync and expects to manage its own engine. We call it in
    a worker thread so we don't block the event loop, and we let alembic.ini
    + alembic/env.py drive the connection (they already build an async engine
    against the same DATABASE_URL).
    """
    import asyncio

    from alembic.config import Config

    from alembic import command

    def _do_upgrade() -> None:
        cfg = Config("alembic.ini")
        command.upgrade(cfg, "head")

    await asyncio.to_thread(_do_upgrade)


# Single process only: scheduler and queue are in-memory (run one worker, not several).
@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.portal_images_dir, exist_ok=True)
    ensure_audio_temp_dir()
    # No queue work runs yet, so every file left here is an orphan.
    sweep_audio_temp()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    # Alembic owns the schema: 0001 builds the baseline on a fresh database and
    # later revisions carry every delta (including one-off data fixes).
    await _run_alembic_upgrade()
    # In the background: rebuilding text indexes must not delay startup.
    collation_task = asyncio.create_task(repair_collation_mismatch_safely())

    await episode_queue.start()

    scheduler.add_job(
        sync_due_sources,
        trigger="interval",
        minutes=5,
        id="sync_due",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    scheduler.add_job(
        episode_queue.stale_check,
        trigger="interval",
        minutes=5,
        id="stale_check",
        replace_existing=True,
    )
    scheduler.add_job(
        sweep_stale_audio_temp,
        trigger="interval",
        minutes=5,
        id="audio_temp_sweep",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    scheduler.add_job(
        run_clustering,
        trigger="cron",
        hour=3,
        minute=0,
        id="daily_clustering",
        replace_existing=True,
    )
    scheduler.start()

    async with async_session() as session:
        result = await session.execute(select(Portal))
        portals = result.scalars().all()
        await portal_manager.start_all(portals)

    yield
    collation_task.cancel()
    await portal_manager.stop_all()
    scheduler.shutdown(wait=False)
    await episode_queue.stop()
    await notify.drain(5)
    await engine.dispose()


app = FastAPI(title="Podcast Transcription and Search", lifespan=lifespan)


@app.middleware("http")
async def main_auth_guard(request: Request, call_next):
    path = request.url.path
    is_static_public = path == "/static" or path.startswith("/static/")
    if path in auth.PUBLIC_PATHS or is_static_public:
        return await call_next(request)

    async with async_session() as session:
        state = await auth.load_main_auth_state(session)

    if not state.enabled:
        return await call_next(request)

    token = request.cookies.get(auth.SESSION_COOKIE)
    payload = auth.read_session_token(state.secret, token, state.password_hash, auth.SESSION_MAX_AGE)
    if payload and payload.get("scope") == "main":
        return await call_next(request)

    if path.startswith("/api/"):
        return JSONResponse({"detail": "authentication required"}, status_code=401)
    next_target = path
    if request.url.query:
        next_target = f"{next_target}?{request.url.query}"
    return RedirectResponse(f"/login?{urlencode({'next': next_target})}", status_code=303)


_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


@app.middleware("http")
async def origin_check(request: Request, call_next):
    # CSRF-lite: block cross-site browser writes to /api/*. Requests without an
    # Origin header (curl, scripts) are allowed. Behind a reverse proxy the Host
    # header could differ from the browser's origin; the admin app is LAN-only
    # and not proxied, so a direct comparison is sufficient here.
    if request.method not in _SAFE_METHODS and request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin is not None:
            origin_host = urlsplit(origin).netloc.lower()
            host = request.headers.get("host", "").lower()
            if not origin_host or origin_host != host:
                return JSONResponse({"detail": "cross-origin request rejected"}, status_code=403)
    return await call_next(request)


app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(api_podcasts.router)
app.include_router(api_episodes.router)
app.include_router(api_queue.router)
app.include_router(api_search.router)
app.include_router(api_settings.router)
app.include_router(api_backup.router)
app.include_router(api_costs.router)
app.include_router(api_saved_searches.router)
app.include_router(api_sync.router)
app.include_router(ui.router)
app.include_router(api_portals.router)
app.include_router(api_abs.router)
app.include_router(api_insights.router)
app.include_router(health.router)
app.include_router(auth_ui.router)
