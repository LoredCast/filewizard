"""Shows the results of jobs in the browser: text (editable), images, audio, video and PDF pages."""

import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from filewizard.db import Job, get_job
from filewizard.pdf_tools import open_pdf
from filewizard.security import ensure_path_is_safe
from filewizard.text_split import read_text

logger = logging.getLogger(__name__)

MAX_TEXT_BYTES = 2 * 1024 * 1024
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".markdown", ".srt", ".vtt", ".csv", ".tsv", ".json", ".xml", ".yml", ".yaml", ".html", ".htm",
    ".tex", ".rst", ".org", ".adoc", ".textile", ".log",
})
# Only types a browser shows without running anything; everything else is download-only.
MEDIA_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
    ".avif": "image/avif", ".bmp": "image/bmp", ".svg": "image/svg+xml",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".m4b": "audio/mp4", ".aac": "audio/aac",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".opus": "audio/ogg",
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
}
PAGE_SIZES = (320, 1400)  # thumbnails, reading
_page_renderers = threading.Semaphore(4)


class TextPayload(BaseModel):
    text: str


def build_files_router(
    *,
    get_db: Callable,
    require_user_or_api: Callable,
    get_paths: Callable[[], Any],
    render_page: Callable[[Path, int, int], bytes],
) -> APIRouter:
    router = APIRouter(prefix="/preview")

    def result_of(job_id: str, db: Session, user: dict) -> tuple[Job, Path]:
        job = get_job(db, job_id)
        if not job or job.user_id != user["sub"]:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job.status != "completed" or not job.processed_filepath:
            raise HTTPException(status_code=404, detail="This job has no file.")
        path = ensure_path_is_safe(Path(job.processed_filepath), [get_paths().PROCESSED_DIR])
        if not path.is_file():
            raise HTTPException(status_code=404, detail="The file was deleted.")
        return job, path

    @router.get("/{job_id}")
    def describe(job_id: str, db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        """What kind of file the job produced and, for text and PDFs, what is needed to show it."""
        _job, path = result_of(job_id, db, user)
        suffix = path.suffix.lower()
        if suffix in TEXT_EXTENSIONS:
            if path.stat().st_size > MAX_TEXT_BYTES:
                with open(path, "rb") as f:
                    text = f.read(MAX_TEXT_BYTES).decode("utf-8", errors="ignore")
                return {"kind": "text", "text": text, "truncated": True}
            return {"kind": "text", "text": read_text(path), "truncated": False}
        if suffix == ".pdf":
            try:
                return {"kind": "pdf", "pages": len(open_pdf(path).pages)}
            except ValueError as e:
                return {"kind": "none", "reason": str(e)}
        if suffix in MEDIA_TYPES:
            return {"kind": MEDIA_TYPES[suffix].split("/")[0]}
        return {"kind": "none"}

    @router.get("/{job_id}/file")
    def content(job_id: str, db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        _job, path = result_of(job_id, db, user)
        media_type = MEDIA_TYPES.get(path.suffix.lower())
        if not media_type:
            raise HTTPException(status_code=415, detail="This file type cannot be shown.")
        # The sandbox keeps an SVG opened on its own from running scripts in the app's origin.
        return FileResponse(path, media_type=media_type, headers={
            "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; media-src 'self'",
            "Cache-Control": "private, no-cache",
        })

    @router.put("/{job_id}/text")
    def save_text(job_id: str, payload: TextPayload, db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        """Replaces the text of a result, e.g. to correct a transcript before it is read aloud."""
        job, path = result_of(job_id, db, user)
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Only text files can be edited.")
        if path.stat().st_size > MAX_TEXT_BYTES:
            raise HTTPException(status_code=413, detail="This file is too large to edit in the browser.")
        text = re.sub(r"\r\n?", "\n", payload.text)
        if b"\r\n" in path.read_bytes():
            text = text.replace("\n", "\r\n")  # text fields drop the carriage returns
        data = text.encode("utf-8", errors="replace")
        if len(data) > MAX_TEXT_BYTES:
            raise HTTPException(status_code=413, detail="The text is too long.")
        temporary = path.with_name(f"{path.stem}.tmp-{uuid.uuid4().hex}{path.suffix}")
        temporary.write_bytes(data)
        temporary.replace(path)
        job.output_filesize = len(data)
        if job.task_type == "transcription":
            job.result_preview = payload.text.strip()[:2000]
        db.commit()
        return {"size": len(data)}

    @router.get("/{job_id}/pages/{page}")
    def page_image(job_id: str, page: int, size: int = PAGE_SIZES[0],
                   db: Session = Depends(get_db), user: dict = Depends(require_user_or_api)):
        """A page of a PDF result as JPEG."""
        _job, path = result_of(job_id, db, user)
        db.close()  # rendering takes a while; don't hold the connection
        if path.suffix.lower() != ".pdf" or page < 1 or size not in PAGE_SIZES:
            raise HTTPException(status_code=400, detail="Invalid page.")
        with _page_renderers:
            try:
                image = render_page(path, page, size)
            except Exception:
                logger.warning("Could not render page %s of %s", page, path.name, exc_info=True)
                raise HTTPException(status_code=422, detail="This page could not be rendered.")
        return Response(image, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    return router
