"""Tests for job history pagination, search/filtering, polling, and output previews."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from filewizard.db import Job, JobCreate, create_job, mark_job_as_completed, update_job_status


def _seed_job(
    db,
    *,
    job_id: str,
    user_id: str = "local_user",
    task_type: str = "conversion",
    filename: str = "file.pdf",
    status: str = "completed",
    parent_job_id: str | None = None,
    preview: str | None = None,
    minutes_ago: int = 0,
):
    created = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).replace(tzinfo=None)
    row = create_job(
        db,
        JobCreate(
            id=job_id,
            user_id=user_id,
            parent_job_id=parent_job_id,
            task_type=task_type,
            original_filename=filename,
            input_filepath=f"/tmp/{filename}",
            processed_filepath=f"/app/processed/{job_id}.txt",
        ),
    )
    if status == "completed":
        mark_job_as_completed(db, job_id, preview=preview)
    elif status != "pending":
        update_job_status(db, job_id, status)
    db.query(Job).filter(Job.id == job_id).update({"created_at": created, "updated_at": created})
    db.commit()
    return row


def test_jobs_pagination_and_zip_subjobs(load_app):
    app_main, _ = load_app(local_only=True)
    with TestClient(app_main.app, base_url="http://testserver") as client:
        db = app_main.SessionLocal()
        try:
            # 5 top-level jobs (j1 newest .. j5 oldest), with j2 being a ZIP batch having 2 sub-jobs
            _seed_job(db, job_id="j1", filename="newest.pdf", minutes_ago=1)
            _seed_job(db, job_id="j2", task_type="unzip", filename="bundle.zip", minutes_ago=2)
            _seed_job(db, job_id="j2-a", parent_job_id="j2", filename="inside_a.pdf", minutes_ago=2)
            _seed_job(db, job_id="j2-b", parent_job_id="j2", filename="inside_b.pdf", minutes_ago=2)
            _seed_job(db, job_id="j3", filename="middle.pdf", minutes_ago=3)
            _seed_job(db, job_id="j4", filename="older.pdf", minutes_ago=4)
            _seed_job(db, job_id="j5", filename="oldest.pdf", minutes_ago=5)
            # Another user's job must never appear
            _seed_job(db, job_id="other", user_id="someone_else", filename="secret.pdf", minutes_ago=0)
        finally:
            db.close()

        # Page 1: limit=2 -> returns j1, j2 plus j2's two sub-jobs; X-Has-More: true
        p1 = client.get("/jobs?offset=0&limit=2")
        assert p1.status_code == 200
        assert p1.headers["x-has-more"] == "true"
        ids1 = [j["id"] for j in p1.json()]
        assert ids1[:2] == ["j1", "j2"]
        assert set(ids1[2:]) == {"j2-a", "j2-b"}

        # Page 2: offset=2, limit=2 -> j3, j4; X-Has-More: true
        p2 = client.get("/jobs?offset=2&limit=2")
        assert p2.status_code == 200
        assert p2.headers["x-has-more"] == "true"
        assert [j["id"] for j in p2.json()] == ["j3", "j4"]

        # Page 3: offset=4, limit=2 -> j5; X-Has-More: false
        p3 = client.get("/jobs?offset=4&limit=2")
        assert p3.status_code == 200
        assert p3.headers["x-has-more"] == "false"
        assert [j["id"] for j in p3.json()] == ["j5"]


def test_jobs_filtering_search_wildcards_since_and_preview(load_app):
    app_main, _ = load_app(local_only=True)
    with TestClient(app_main.app, base_url="http://testserver") as client:
        db = app_main.SessionLocal()
        try:
            _seed_job(
                db,
                job_id="tr1",
                task_type="transcription",
                filename="Team_Meeting_100%.mp3",
                status="completed",
                preview="Hello everyone, welcome to the sync.",
                minutes_ago=10,
            )
            _seed_job(
                db,
                job_id="ocr1",
                task_type="ocr",
                filename="Invoice_2026.pdf",
                status="completed",
                preview="Invoice #42 Total $99",
                minutes_ago=8,
            )
            _seed_job(
                db,
                job_id="ocr2",
                task_type="ocr-image",
                filename="Receipt_Scan.png",
                status="failed",
                minutes_ago=6,
            )
            _seed_job(
                db,
                job_id="conv1",
                task_type="conversion",
                filename="Notes.md",
                status="completed",
                preview="Successfully converted file.",
                minutes_ago=4,
            )
            _seed_job(
                db,
                job_id="acad1",
                task_type="academic_pandoc",
                filename="Paper.zip",
                status="completed",
                minutes_ago=2,
            )
        finally:
            db.close()

        # Status filter
        failed = client.get("/jobs?status=failed").json()
        assert [j["id"] for j in failed] == ["ocr2"]

        # Task filter groups ocr + ocr-image, and conversion + academic_pandoc
        ocr_jobs = client.get("/jobs?task_type=ocr").json()
        assert {j["id"] for j in ocr_jobs} == {"ocr1", "ocr2"}

        conv_jobs = client.get("/jobs?task_type=conversion").json()
        assert {j["id"] for j in conv_jobs} == {"conv1", "acad1"}

        # Case-insensitive filename search & literal LIKE wildcard escaping
        inv = client.get("/jobs?q=invoice").json()
        assert [j["id"] for j in inv] == ["ocr1"]

        pct = client.get("/jobs?q=100%25").json()
        assert [j["id"] for j in pct] == ["tr1"]
        assert pct[0]["result_preview"] == "Hello everyone, welcome to the sync."

        # Combined filters
        combo = client.get("/jobs?status=completed&task_type=ocr&q=2026").json()
        assert [j["id"] for j in combo] == ["ocr1"]

        # Incremental ?since= polling returns only recently updated rows
        since_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        recent_resp = client.get("/jobs", params={"since": since_ts})
        assert recent_resp.status_code == 200
        assert {j["id"] for j in recent_resp.json()} == {"conv1", "acad1"}

        # Index page includes history filter controls, Load More button, and preview modal
        html = client.get("/").text
        assert 'id="history-search-input"' in html
        assert 'id="history-status-filter"' in html
        assert 'id="history-task-filter"' in html
        assert 'id="load-more-jobs-btn"' in html
        assert 'id="preview-dialog"' in html
        assert 'id="preview-copy-btn"' in html
