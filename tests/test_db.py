"""Tests for database pragmas, JobSchema serialization, and CRUD helpers."""

from datetime import datetime, timezone

from sqlalchemy import text

from filewizard.db import Base, JobCreate, JobSchema, create_engine_and_session, create_job, update_job_status


def test_sqlite_pragmas_and_job_schema_serialization(tmp_path):
    engine, session_local = create_engine_and_session(f"sqlite:///{tmp_path / 'jobs.db'}")
    Base.metadata.create_all(bind=engine)

    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode;")).scalar().lower() == "wal"
        assert conn.execute(text("PRAGMA busy_timeout;")).scalar() == 30000

    db = session_local()
    try:
        job = create_job(
            db,
            JobCreate(
                id="job-1",
                user_id="user-1",
                task_type="conversion",
                original_filename="report.md",
                input_filepath="/app/uploads/report_job-1.md",
                processed_filepath="/app/processed/report_job-1.pdf",
            ),
        )
        dumped = JobSchema.model_validate(job).model_dump(mode="json")
        # Never leaks internal directory path
        assert dumped["processed_filepath"] == "report_job-1.pdf"
        # Valid single-Z UTC ISO timestamp (never "+00:00Z")
        assert dumped["created_at"].endswith("Z")
        assert "+00:00Z" not in dumped["created_at"]

        # Aware datetime also serializes cleanly without "+00:00Z"
        aware = datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)
        schema = JobSchema(
            id="job-2",
            task_type="ocr",
            status="completed",
            progress=100,
            original_filename="scan.pdf",
            processed_filepath="/srv/secret/path/scan_job-2.pdf",
            created_at=aware,
            updated_at=aware,
        )
        dumped2 = schema.model_dump(mode="json")
        assert dumped2["created_at"] == "2026-11-19T12:00:00Z"
        assert dumped2["processed_filepath"] == "scan_job-2.pdf"

        # Cancelled job stays cancelled
        update_job_status(db, "job-1", "cancelled")
        after = update_job_status(db, "job-1", "completed", progress=100)
        assert after.status == "cancelled"
    finally:
        db.close()
