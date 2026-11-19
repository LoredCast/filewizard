"""Webhook notification delivery with subpath-safe download URLs and retries."""

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx
from sqlalchemy.orm import Session

from filewizard.db import get_job

logger = logging.getLogger(__name__)

WEBHOOK_ATTEMPTS = 3


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.isoformat() + "Z"


def build_download_url(filename: str, app_public_url: Optional[str], base_url: Optional[str]) -> str:
    """Builds a download URL honoring app_public_url (including subpaths) or falling back to base_url."""
    public = (app_public_url or "").strip() or (base_url or "").strip()
    if not public:
        return f"/download/{filename}"
    return f"{public.rstrip('/')}/download/{filename}"


def send_webhook_notification(
    job_id: str,
    app_config: Dict[str, Any],
    base_url: str,
    session_factory: Callable[[], Session],
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    client_factory: Callable[[], httpx.Client] = httpx.Client,
) -> None:
    """
    Sends a notification to the callback URL if one is configured for the job.
    Connection errors, 5xx, and 429 responses are retried (3 attempts, 2 s and 4 s apart).
    Redirects are disabled so an allowed callback URL cannot redirect into internal targets.
    """
    webhook_config = app_config.get("webhook_settings", {})
    if not webhook_config.get("enabled", False):
        return

    db = session_factory()
    try:
        job = get_job(db, job_id)
        if not job or not job.callback_url:
            return

        download_url = None
        if job.status == "completed" and job.processed_filepath:
            filename = Path(job.processed_filepath).name
            public_url = app_config.get("app_settings", {}).get("app_public_url")
            if not (public_url or "").strip() and not (base_url or "").strip():
                logger.warning(f"app_public_url is not set. Cannot generate a full download URL for job {job_id}.")
            download_url = build_download_url(filename, public_url, base_url)

        callback_url = job.callback_url
        payload = {
            "job_id": job.id,
            "status": job.status,
            "original_filename": job.original_filename,
            "download_url": download_url,
            "error_message": job.error_message,
            "created_at": _iso_utc(job.created_at),
            "updated_at": _iso_utc(job.updated_at),
        }
    except Exception as e:
        logger.exception(f"An unexpected error occurred in send_webhook_notification for job {job_id}: {e}")
        return
    finally:
        db.close()

    headers = {"Content-Type": "application/json", "User-Agent": "FileProcessor-Webhook/1.0"}
    token = webhook_config.get("callback_bearer_token")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(1, WEBHOOK_ATTEMPTS + 1):
        try:
            with client_factory() as client:
                response = client.post(
                    callback_url,
                    json=payload,
                    headers=headers,
                    timeout=15,
                    follow_redirects=False,
                )
            if response.is_success:
                logger.info(f"Sent webhook notification for job {job_id} to {callback_url} (Status: {response.status_code})")
                return
            problem = f"non-2xx response {response.status_code}"
            retryable = response.status_code >= 500 or response.status_code == 429
        except httpx.RequestError as e:
            problem, retryable = f"request error: {e}", True
        except Exception as e:
            logger.exception(f"An unexpected error occurred sending the webhook for job {job_id}: {e}")
            return
        if not retryable or attempt == WEBHOOK_ATTEMPTS:
            logger.error(f"Webhook for job {job_id} to {callback_url} failed after {attempt} attempt(s): {problem}")
            return
        logger.warning(f"Webhook for job {job_id} to {callback_url} failed ({problem}); retrying.")
        sleep_fn(2 ** attempt)
