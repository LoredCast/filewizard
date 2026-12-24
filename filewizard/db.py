"""Database models, Pydantic schemas, and Job CRUD helpers."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, field_serializer
from sqlalchemy import Column, DateTime, Index, Integer, String, Text, create_engine, event, inspect, text
from sqlalchemy.exc import OperationalError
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
    # Pipelines: the job whose result is this job's input, and the options (JSON) of a step that
    # still waits for it. Starting the step clears them.
    source_job_id = Column(String, nullable=True)
    step_options = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utc_now_naive)
    updated_at = Column(DateTime, default=_utc_now_naive, onupdate=_utc_now_naive)

    __table_args__ = (
        # The job history (newest first) and its incremental polling (changed since ...).
        Index("ix_jobs_user_created", "user_id", "created_at"),
        Index("ix_jobs_user_updated", "user_id", "updated_at"),
        # Downloads look up the job that owns a file.
        Index("ix_jobs_processed_filepath", "processed_filepath"),
        Index("ix_jobs_source_job_id", "source_job_id"),
    )


# Task type of PDFs uploaded for the page editor: no job of their own, so the history leaves them out.
SOURCE_TASK = "source"


def add_missing_columns(engine) -> None:
    """create_all() leaves existing tables as they are; adds the columns that newer versions brought."""
    if not inspect(engine).has_table(Job.__tablename__):
        return
    known = {column["name"] for column in inspect(engine).get_columns(Job.__tablename__)}
    for column in (Job.__table__.c.source_job_id, Job.__table__.c.step_options):
        if column.name in known:
            continue
        try:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {Job.__tablename__} ADD COLUMN {column.name} {column.type.compile(engine.dialect)}"))
        except OperationalError as e:
            if "duplicate column" not in str(e).lower():  # another process was faster
                raise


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
    source_job_id: Optional[str] = None
    step_options: Optional[str] = None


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
    source_job_id: Optional[str] = None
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


class TaskPayload(BaseModel):
    """A task and its options, for an uploaded file or for the result of another job."""
    task_type: str
    model_size: str = ""
    language: str = ""  # Optional ISO 639 code for Whisper (blank/'auto' = auto-detect)
    model_name: str = ""
    output_format: str = ""
    generate_timestamps: bool = False
    ocr_language: str = ""  # e.g. "eng" or "eng+spa"; defaults to ocr_settings.ocrmypdf.language
    tts_format: str = "wav"  # wav, mp3 or m4b (audiobook with chapters)
    skip_characters: Optional[str] = None  # characters not to read aloud; None = tts_settings.skip_characters
    skip_chapters: str = ""  # numbers, ranges and parts of titles: "1-3, 7, Appendix"
    skip_front_matter: bool = True  # leave out cover, table of contents, copyright page, index, ...
    pdf_pages: str = ""  # pages to keep, in this order: "3, 1-2, 5-"; "" = all
    pdf_rotate: int = 0  # 90, 180 or 270 degrees clockwise
    pdf_split_every: int = 0  # pages per file; 0 = one file
    pdf_compress: str = ""  # high, medium or small
    split_parts: int = 0  # number of files a text is split into


class FinalizeUploadPayload(TaskPayload):
    upload_id: str
    original_filename: str
    total_chunks: int
    callback_url: Optional[str] = None  # For API chunked uploads


class PdfPage(BaseModel):
    job_id: str
    page: int
    rotate: int = 0


class PdfEditPayload(BaseModel):
    pages: List[PdfPage]
    split_every: int = 0
    compress: str = ""
    name: str = ""


class TranscribeUrlPayload(BaseModel):
    url: str
    model_size: str = ""
    language: str = ""  # Optional ISO 639 code for Whisper (blank/'auto' = auto-detect)
    generate_timestamps: bool = False
    callback_url: Optional[str] = None


class JobSelection(BaseModel):
    job_ids: List[str]


class JobStatusRequest(BaseModel):
    job_ids: List[str]


class ApiKey(Base):
    __tablename__ = "api_keys"
    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    user_email = Column(String, nullable=True)
    name = Column(String, nullable=False)
    key_prefix = Column(String, nullable=False)
    key_hash = Column(String, unique=True, index=True, nullable=False)
    created_at = Column(DateTime, default=_utc_now_naive)
    last_used_at = Column(DateTime, nullable=True)
    revoked_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_api_keys_user_created", "user_id", "created_at"),
    )


class ApiKeyCreate(BaseModel):
    name: str


class ApiKeySchema(BaseModel):
    id: str
    name: str
    key_prefix: str
    created_at: datetime
    last_used_at: Optional[datetime] = None
    revoked_at: Optional[datetime] = None
    model_config = ConfigDict(from_attributes=True)

    @field_serializer("created_at", "last_used_at", "revoked_at")
    def serialize_optional_dt(self, dt: Optional[datetime], _info):
        if dt is None:
            return None
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt.isoformat() + "Z"


class ApiKeyCreatedSchema(ApiKeySchema):
    api_key: str


def create_api_key(
    db: Session,
    *,
    key_id: str,
    user_id: str,
    user_email: Optional[str],
    name: str,
    key_prefix: str,
    key_hash: str,
) -> ApiKey:
    row = ApiKey(
        id=key_id,
        user_id=user_id,
        user_email=user_email,
        name=name,
        key_prefix=key_prefix,
        key_hash=key_hash,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_api_keys(db: Session, user_id: str, include_revoked: bool = False) -> List[ApiKey]:
    query = db.query(ApiKey).filter(ApiKey.user_id == user_id)
    if not include_revoked:
        query = query.filter(ApiKey.revoked_at.is_(None))
    return query.order_by(ApiKey.created_at.desc()).all()


def revoke_api_key(db: Session, key_id: str, user_id: str) -> Optional[ApiKey]:
    row = (
        db.query(ApiKey)
        .filter(ApiKey.id == key_id, ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
        .first()
    )
    if not row:
        return None
    row.revoked_at = _utc_now_naive()
    db.commit()
    db.refresh(row)
    return row


def get_active_api_key_by_hash(db: Session, key_hash: str) -> Optional[ApiKey]:
    return (
        db.query(ApiKey)
        .filter(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None))
        .first()
    )


def touch_api_key_last_used(db: Session, api_key: ApiKey, min_interval_seconds: int = 60) -> None:
    """Updates last_used_at at most once per min_interval_seconds to avoid write contention."""
    now = _utc_now_naive()
    if api_key.last_used_at and (now - api_key.last_used_at).total_seconds() < min_interval_seconds:
        return
    api_key.last_used_at = now
    db.commit()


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


def save_job(db: Session, job: JobCreate) -> Job:
    """Creates the job, or fills in the details of a pipeline step that was waiting."""
    existing = get_job(db, job.id)
    if existing is None:
        return create_job(db, job)
    for key, value in job.model_dump(exclude_none=True).items():
        setattr(existing, key, value)
    db.commit()
    return existing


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
