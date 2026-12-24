"""Job history, cancellation, deletion, status polling, and file download routes."""

import logging
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from filewizard.db import (
    SOURCE_TASK,
    Job,
    JobSchema,
    JobSelection,
    JobStatusRequest,
    get_job,
    get_jobs,
    update_job_status,
)
from filewizard.security import ensure_path_is_safe, safe_basename

logger = logging.getLogger(__name__)

FINAL_JOB_STATES = ("completed", "failed", "cancelled")
MAX_SELECTED_JOBS = 1000
JOB_HISTORY_LIMIT = 100
MAX_JOB_HISTORY_LIMIT = 200
MAX_CHANGED_JOBS = 5000


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

# Formats that are compressed already; they are stored in ZIP downloads as they are.
PRECOMPRESSED_SUFFIXES = frozenset({
    ".7z", ".aac", ".avif", ".azw3", ".bz2", ".cbz", ".docx", ".epub", ".flac", ".gif", ".gz", ".heic",
    ".heif", ".jpeg", ".jpg", ".jxl", ".m4a", ".m4b", ".m4v", ".mkv", ".mobi", ".mov", ".mp3", ".mp4", ".odp",
    ".ods", ".odt", ".ogg", ".opus", ".pdf", ".png", ".pptx", ".webm", ".webp", ".xlsx", ".xz", ".zip",
})


def delete_job_files(jobs, processed_dir: Path) -> tuple[int, list]:
    """Deletes the processed files of the given jobs. Returns (deleted_count, failed_names)."""
    deleted_count, errors = 0, []
    for job in jobs:
        if job.processed_filepath:
            try:
                p = ensure_path_is_safe(Path(job.processed_filepath), [processed_dir])
                if p.is_file():
                    p.unlink()
                    deleted_count += 1
            except Exception:
                errors.append(Path(job.processed_filepath).name)
                logger.exception(f"Could not delete file {Path(job.processed_filepath).name}")
    return deleted_count, errors


def delete_jobs_and_files(
    db: Session,
    jobs: list,
    processed_dir: Path,
    upload_dirs: List[Path],
) -> tuple[list, int]:
    """
    Deletes jobs with their processed files (and the inputs of jobs that never started).
    Active jobs are cancelled first so running tools get killed. Returns (deleted_ids, files_deleted).
    """
    active_ids = [job.id for job in jobs if job.status in ("pending", "processing")]
    if active_ids:
        db.query(Job).filter(Job.id.in_(active_ids)).update({"status": "cancelled"}, synchronize_session=False)
        db.commit()
    files_deleted, _errors = delete_job_files(jobs, processed_dir)
    for job in jobs:
        if job.id in active_ids and job.input_filepath:
            try:
                input_path = ensure_path_is_safe(Path(job.input_filepath), upload_dirs)
                input_path.unlink(missing_ok=True)
            except Exception:
                logger.debug(f"Could not remove input of deleted job {job.id}", exc_info=True)
    deleted_ids = [job.id for job in jobs]
    for start in range(0, len(deleted_ids), 500):
        db.query(Job).filter(Job.id.in_(deleted_ids[start:start + 500])).delete(synchronize_session=False)
    db.commit()
    return deleted_ids, files_deleted


def parse_timestamp(value: str) -> datetime:
    """Parses an ISO 8601 timestamp (as sent in JobSchema) into the naive UTC the database stores."""
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise HTTPException(status_code=400, detail=f"Invalid timestamp '{value}'.")
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def content_disposition(filename: str) -> str:
    """Attachment header with an ASCII fallback and an RFC 5987 UTF-8 name."""
    fallback = safe_basename(filename)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"


def zip_files_response(entries: List[tuple], download_name: str) -> StreamingResponse:
    """
    Builds a ZIP of (path, archive_name) entries in a spooled temp file (memory up to 32 MB,
    disk beyond) and streams it. Call via run_in_threadpool: zipping blocks.
    """
    spool = tempfile.SpooledTemporaryFile(max_size=32 * 1024 * 1024)
    used_names = set()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for file_path, arcname in entries:
            stem, suffix = Path(arcname).stem, Path(arcname).suffix
            unique_name, counter = arcname, 1
            while unique_name in used_names:
                counter += 1
                unique_name = f"{stem} ({counter}){suffix}"
            used_names.add(unique_name)
            # Deflating media, PDFs or Office files costs a lot of CPU and saves next to nothing.
            compress_type = (
                zipfile.ZIP_STORED
                if Path(file_path).suffix.lower() in PRECOMPRESSED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            zip_file.write(file_path, arcname=unique_name, compress_type=compress_type)
    spool.seek(0)

    def iter_file():
        try:
            while chunk := spool.read(1024 * 1024):
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        iter_file(),
        media_type="application/zip",
        headers={"Content-Disposition": content_disposition(download_name)},
    )


def build_jobs_router(
    *,
    get_db: Callable,
    require_user: Callable,
    require_user_or_api: Callable,
    get_paths: Callable[[], Any],
) -> APIRouter:
    router = APIRouter()

    @router.post("/jobs/delete")
    def delete_selected_jobs(
        payload: JobSelection,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user_or_api),
    ):
        """Deletes the selected jobs of the current user, their files and, for ZIP batches, their sub-jobs."""
        paths = get_paths()
        job_ids = list(dict.fromkeys(payload.job_ids))[:MAX_SELECTED_JOBS]
        if not job_ids:
            raise HTTPException(status_code=400, detail="No job IDs provided.")
        jobs = db.query(Job).filter(Job.id.in_(job_ids), Job.user_id == user["sub"]).all()
        batch_ids = [job.id for job in jobs if job.task_type == "unzip"]
        if batch_ids:
            known = {job.id for job in jobs}
            jobs += [
                child
                for child in db.query(Job).filter(Job.parent_job_id.in_(batch_ids), Job.user_id == user["sub"]).all()
                if child.id not in known
            ]
        deleted_ids, files_deleted = delete_jobs_and_files(
            db, jobs, paths.PROCESSED_DIR, [paths.UPLOADS_DIR, paths.CHUNK_TMP_DIR]
        )
        logger.info(f"User {user['sub']} deleted {len(deleted_ids)} jobs and {files_deleted} files.")
        return {"deleted": deleted_ids, "files_deleted": files_deleted}

    @router.post("/settings/clear-history")
    def clear_job_history(db: Session = Depends(get_db), user: dict = Depends(require_user)):
        """
        Deletes the user's job records together with their processed files (they'd be unreachable
        otherwise). Running jobs are cancelled first, so their converters are stopped.
        """
        paths = get_paths()
        try:
            deleted_ids, files_deleted = delete_jobs_and_files(
                db,
                db.query(Job).filter(Job.user_id == user["sub"]).all(),
                paths.PROCESSED_DIR,
                [paths.UPLOADS_DIR, paths.CHUNK_TMP_DIR],
            )
            logger.info(f"Cleared {len(deleted_ids)} jobs and {files_deleted} files for user {user['sub']}.")
            return {"deleted_count": len(deleted_ids), "files_deleted": files_deleted}
        except Exception:
            db.rollback()
            logger.exception("Failed to clear job history")
            raise HTTPException(status_code=500, detail="Database error while clearing history.")

    @router.post("/settings/delete-files")
    def delete_processed_files(db: Session = Depends(get_db), user: dict = Depends(require_user)):
        # All of the user's jobs, not just the 100 most recent ones.
        paths = get_paths()
        deleted_count, errors = delete_job_files(get_jobs(db, user_id=user["sub"], limit=None), paths.PROCESSED_DIR)
        if errors:
            raise HTTPException(status_code=500, detail=f"Could not delete some files: {', '.join(errors)}")
        logger.info(f"Deleted {deleted_count} files for user {user['sub']}.")
        return {"deleted_count": deleted_count}

    @router.post("/job/{job_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
    def cancel_job(job_id: str, db: Session = Depends(get_db), user: dict = Depends(require_user)):
        job = get_job(db, job_id)
        if not job or job.user_id != user["sub"]:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job.status in ["pending", "processing"]:
            job = update_job_status(db, job_id, status="cancelled")
            # The updated job lets the page show the new state without waiting for its next poll.
            return {
                "message": "Job cancellation requested.",
                "job": JobSchema.model_validate(job).model_dump() if job else None,
            }
        raise HTTPException(status_code=400, detail=f"Job is already in a final state ({job.status}).")

    @router.get("/jobs", response_model=List[JobSchema])
    def get_all_jobs(
        response: Response,
        since: Optional[str] = None,
        offset: int = 0,
        limit: int = JOB_HISTORY_LIMIT,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
        q: Optional[str] = None,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user_or_api),
    ):
        """
        Without `since`: a page of the user's top-level jobs (filtered by optional status,
        task_type, and case-insensitive filename query `q`), each ZIP batch together with all of
        its sub-jobs. Sets the `X-Has-More` response header ("true" / "false") for pagination.
        With `since` (an ISO timestamp, e.g. the newest updated_at seen so far): only the jobs
        created or changed at or after that time, which keeps polling cheap.
        """
        if since:
            return (
                db.query(Job)
                .filter(Job.user_id == user["sub"], Job.task_type != SOURCE_TASK, Job.updated_at >= parse_timestamp(since))
                .order_by(Job.updated_at)
                .limit(MAX_CHANGED_JOBS)
                .all()
            )
        safe_offset = max(0, offset)
        safe_limit = max(1, min(MAX_JOB_HISTORY_LIMIT, limit))

        query = db.query(Job).filter(Job.user_id == user["sub"], Job.task_type != SOURCE_TASK, Job.parent_job_id.is_(None))
        if status and status.strip():
            query = query.filter(Job.status == status.strip().lower())
        if task_type and task_type.strip():
            tt = task_type.strip().lower()
            if tt == "ocr":
                query = query.filter(Job.task_type.in_(["ocr", "ocr-image"]))
            elif tt == "conversion":
                query = query.filter(Job.task_type.in_(["conversion", "academic_pandoc"]))
            else:
                query = query.filter(Job.task_type == tt)
        if q and q.strip():
            escaped = _escape_like(q.strip().lower())
            query = query.filter(func.lower(Job.original_filename).like(f"%{escaped}%", escape="\\"))

        rows = (
            query.order_by(Job.created_at.desc(), Job.id.desc())
            .offset(safe_offset)
            .limit(safe_limit + 1)
            .all()
        )
        has_more = len(rows) > safe_limit
        jobs = rows[:safe_limit]
        response.headers["X-Has-More"] = "true" if has_more else "false"

        batch_ids = [job.id for job in jobs if job.task_type == "unzip"]
        for start in range(0, len(batch_ids), 500):
            jobs += (
                db.query(Job)
                .filter(Job.parent_job_id.in_(batch_ids[start:start + 500]), Job.user_id == user["sub"])
                .order_by(Job.created_at.desc())
                .all()
            )
        return jobs

    @router.get("/job/{job_id}", response_model=JobSchema)
    def get_job_status(job_id: str, db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        job = get_job(db, job_id)
        if not job or job.user_id != user["sub"]:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    @router.post("/api/v1/jobs/status", response_model=List[JobSchema])
    def get_jobs_status(
        payload: JobStatusRequest,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user_or_api),
    ):
        """
        Accepts a list of job IDs and returns their current status.
        This is used by the frontend for polling active jobs.
        """
        if not payload.job_ids:
            return []
        return db.query(Job).filter(Job.id.in_(payload.job_ids), Job.user_id == user["sub"]).all()

    @router.get("/download/{filename}")
    def download_file(filename: str, db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        paths = get_paths()
        file_path = ensure_path_is_safe(paths.PROCESSED_DIR / filename, [paths.PROCESSED_DIR])
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        # API users can download files they own via webhook URL. UI users need session.
        job_owner_id = user.get("sub") if user else None
        job = db.query(Job).filter(Job.processed_filepath == str(file_path), Job.user_id == job_owner_id).first()
        if not job:
            raise HTTPException(status_code=403, detail="You do not have permission to download this file.")
        download_filename = Path(job.original_filename).stem + Path(job.processed_filepath).suffix
        return FileResponse(path=file_path, filename=download_filename, media_type="application/octet-stream")

    @router.post("/download/batch", response_class=StreamingResponse)
    async def download_batch(
        request: Request,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user_or_api),
    ):
        """
        ZIP of the selected jobs' results. Takes JSON ({"job_ids": [...]}) or a form with repeated
        job_ids fields; the web UI submits a form so the browser streams the download to disk.
        """
        paths = get_paths()
        if request.headers.get("content-type", "").startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
            job_ids = [str(v) for v in (await request.form()).getlist("job_ids")]
        else:
            try:
                job_ids = JobSelection.model_validate(await request.json()).job_ids
            except ValueError:
                raise HTTPException(status_code=422, detail='Expected {"job_ids": [...]}.')
        job_ids = list(dict.fromkeys(job_ids))[:MAX_SELECTED_JOBS]
        if not job_ids:
            raise HTTPException(status_code=400, detail="No job IDs provided.")

        entries = []
        for job in db.query(Job).filter(Job.id.in_(job_ids), Job.user_id == user["sub"], Job.status == "completed").all():
            if job.processed_filepath:
                file_path = ensure_path_is_safe(Path(job.processed_filepath), [paths.PROCESSED_DIR])
                if file_path.exists():
                    entries.append((file_path, f"{Path(safe_basename(job.original_filename)).stem}_{job.id}{file_path.suffix}"))

        return await run_in_threadpool(zip_files_response, entries, f"file-wizard-batch-{uuid.uuid4().hex[:8]}.zip")

    @router.get("/download/zip-batch/{job_id}", response_class=StreamingResponse)
    async def download_zip_batch(
        job_id: str,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user_or_api),
    ):
        """Downloads all processed files from a ZIP upload batch as a new ZIP file."""
        paths = get_paths()
        parent_job = get_job(db, job_id)
        if not parent_job or parent_job.user_id != user["sub"]:
            raise HTTPException(status_code=404, detail="Parent job not found.")
        if parent_job.task_type != "unzip":
            raise HTTPException(status_code=400, detail="This job is not a batch upload.")

        child_jobs = db.query(Job).filter(Job.parent_job_id == job_id, Job.status == "completed").all()
        if not child_jobs:
            raise HTTPException(status_code=404, detail="No completed sub-jobs found for this batch.")

        entries = []
        for job in child_jobs:
            if job.processed_filepath:
                file_path = ensure_path_is_safe(Path(job.processed_filepath), [paths.PROCESSED_DIR])
                if file_path.exists():
                    entries.append((file_path, f"{Path(safe_basename(job.original_filename)).stem}{file_path.suffix}"))

        if not entries:
            raise HTTPException(status_code=404, detail="No processed files found for the completed sub-jobs.")

        batch_filename = f"{Path(parent_job.original_filename).stem}_processed.zip"
        return await run_in_threadpool(zip_files_response, entries, batch_filename)

    return router
