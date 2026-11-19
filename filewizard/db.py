"""Database models, Pydantic schemas, and Job CRUD helpers."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, field_serializer
from sqlalchemy import Column, DateTime, Index, Integer, String, Text, create_engine, event
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

logger = logging.getLogger(__name__)

Base = declarative_base()


def create_engine_and_session(database_url: str):
    """Creates a SQLite engine with WAL mode and busy_timeout enabled."""
    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=NullPool,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
        finally:
            cursor.close()

    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, session_local


def _utc_now_naive() -> datetime:
    """Naive UTC timestamp matching SQLite storage so naive/aware comparisons stay consistent."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Job(Base):
    __tablename__ = "jobs"
    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=True)
    parent_job_id = Column(String, index=True, nullable=True)
    task_type = Column(String, index=True)
    status = Column(String, default="pending")
    progress = Column(Integer, default=0)
    original_filename = Column(String)
    input_filepath = Column(String)
    input_filesize = Column(Integer, nullable=True)
    processed_filepath = Column(String, nullable=True)
    output_filesize = Column(Integer, nullable=True)
    result_preview = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    callback_url = Column(String, nullable=True)
    created_at = Column(DateTime, default=_utc_now_naive)
    updated_at = Column(DateTime, default=_utc_now_naive, onupdate=_utc_now_naive)

    __table_args__ = (
        # The job history (newest first) and its incremental polling (changed since ...).
        Index("ix_jobs_user_created", "user_id", "created_at"),
        Index("ix_jobs_user_updated", "user_id", "updated_at"),
        # Downloads look up the job that owns a file.
        Index("ix_jobs_processed_filepath", "processed_filepath"),
    )


class JobCreate(BaseModel):
    id: str
    user_id: Optional[str] = None
    parent_job_id: Optional[str] = None
    task_type: str
    original_filename: str
    input_filepath: str
    input_filesize: Optional[int] = None
    callback_url: Optional[str] = None
    processed_filepath: Optional[str] = None


class JobSchema(BaseModel):
    id: str
    parent_job_id: Optional[str] = None
    task_type: str
    status: str
    progress: int
    original_filename: str
    input_filesize: Optional[int] = None
    output_filesize: Optional[int] = None
    processed_filepath: Optional[str] = None
    result_preview: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    model_config = ConfigDict(from_attributes=True)

    @field_serializer("created_at", "updated_at")
    def serialize_dt(self, dt: datetime, _info):
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt.isoformat() + "Z"

    @field_serializer("processed_filepath")
    def serialize_processed_filepath(self, value: Optional[str], _info):
        """Expose only the basename so internal server paths are not leaked to clients."""
        return Path(value).name if value else None


class FinalizeUploadPayload(BaseModel):
    upload_id: str
    original_filename: str
    total_chunks: int
    task_type: str
    model_size: str = ""
    model_name: str = ""
    output_format: str = ""
    generate_timestamps: bool = False
    ocr_language: str = ""  # e.g. "eng" or "eng+spa"; defaults to ocr_settings.ocrmypdf.language
    callback_url: Optional[str] = None  # For API chunked uploads


class JobSelection(BaseModel):
    job_ids: List[str]


class JobStatusRequest(BaseModel):
    job_ids: List[str]


def get_job(db: Session, job_id: str) -> Optional[Job]:
    return db.query(Job).filter(Job.id == job_id).first()


def get_jobs(db: Session, user_id: Optional[str] = None, skip: int = 0, limit: Optional[int] = 100) -> List[Job]:
    query = db.query(Job)
    if user_id:
        query = query.filter(Job.user_id == user_id)
    query = query.order_by(Job.created_at.desc()).offset(skip)
    return (query.limit(limit) if limit else query).all()


def create_job(db: Session, job: JobCreate) -> Job:
    db_job = Job(**job.model_dump())
    db.add(db_job)
    db.commit()
    db.refresh(db_job)
    return db_job


def update_job_status(
    db: Session,
    job_id: str,
    status: str,
    progress: Optional[int] = None,
    error: Optional[str] = None,
) -> Optional[Job]:
    # End the current transaction so the committed row is read (e.g. a cancellation by the web process).
    try:
        db.commit()
    except Exception:
        db.rollback()
    db_job = get_job(db, job_id)
    if db_job:
        if db_job.status == "cancelled" and status != "cancelled":
            # A cancelled job stays cancelled even if its task later finishes or fails.
            return db_job
        db_job.status = status
        if progress is not None:
            db_job.progress = progress
        if error:
            db_job.error_message = error
        db.commit()
    return db_job


def mark_job_as_completed(
    db: Session,
    job_id: str,
    output_filepath_str: Optional[str] = None,
    preview: Optional[str] = None,
) -> Optional[Job]:
    db_job = get_job(db, job_id)
    if db_job and db_job.status != "cancelled":
        if preview:
            db_job.result_preview = preview.strip()[:2000]
        if output_filepath_str:
            try:
                output_path = Path(output_filepath_str)
                if output_path.exists():
                    db_job.output_filesize = output_path.stat().st_size
            except Exception:
                logger.exception(f"Could not stat output file {output_filepath_str} for job {job_id}")
        update_job_status(db, job_id, "completed", progress=100)
    return db_job
