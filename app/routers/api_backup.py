import asyncio
from datetime import date

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.services import backup

router = APIRouter(prefix="/api/backup", tags=["backup"])

_CHUNK = 1024 * 1024


@router.get("/download")
async def download_backup(background: BackgroundTasks):
    path = backup.temp_path(".dump")
    try:
        await backup.dump_to(path)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Backup failed: {e}") from e
    background.add_task(path.unlink, missing_ok=True)
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=f"podcast-backup-{date.today().isoformat()}.dump",
    )


@router.post("/restore")
async def restore_backup(file: UploadFile = File(...), confirm: str = Form("")):
    if confirm != backup.CONFIRM_WORD:
        raise HTTPException(status_code=400, detail=f"Type {backup.CONFIRM_WORD} to confirm the restore.")
    path = backup.temp_path(".upload")
    try:
        with open(path, "wb") as out:
            while chunk := await file.read(_CHUNK):
                await asyncio.to_thread(out.write, chunk)
        revision = await backup.restore_from(path)
    except backup.BackupBusy as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except backup.BackupError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Restore failed; the database was not changed: {e}") from e
    finally:
        path.unlink(missing_ok=True)
    return {"status": "restored", "schema": revision}
