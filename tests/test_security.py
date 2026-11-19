"""Unit and integration tests for security, path, archive, command, and CSRF protections."""

import zipfile

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from filewizard.security import (
    RateLimiter,
    check_free_disk_space,
    ensure_path_is_safe,
    is_allowed_callback_url,
    is_csrf_safe,
    resolve_whisper_model,
    safe_basename,
    safe_extract_zip,
    sanitize_filename,
    sanitize_output,
    validate_and_build_command,
    validate_file_type,
    validate_tts_model_name,
    validate_whisper_language,
)
from filewizard.db import Base, JobCreate, create_engine_and_session, create_job, mark_job_as_completed
from filewizard.webhooks import build_download_url, send_webhook_notification
import httpx
import json


def test_ensure_path_is_safe_blocks_traversal(tmp_path):
    allowed = tmp_path / "uploads"
    allowed.mkdir()
    good = allowed / "file.pdf"
    assert ensure_path_is_safe(good, [allowed]) == good.resolve()

    with pytest.raises(ValueError):
        ensure_path_is_safe(allowed / ".." / "secret.txt", [allowed])


def test_safe_basename_preserves_extension_for_non_ascii_and_strips_dirs():
    assert safe_basename("文件.pdf") == "file.pdf"
    assert safe_basename("../../etc/passwd") == "passwd"
    assert safe_basename("my report (final).DOCX") == "my_report_final.docx"
    assert safe_basename("bad.ext_too_long_suffix") == "bad.ext_too_long_suffix"
    assert safe_basename("") == "file"


def test_sanitize_helpers():
    assert "&lt;script&gt;" in sanitize_output("<script>alert(1)</script>")
    assert len(sanitize_output("a" * 5000)) == 2000
    assert ".." not in sanitize_filename("../../evil.pdf")


def test_safe_extract_zip_filters_junk_symlinks_and_enforces_limits(tmp_path):
    zpath = tmp_path / "archive.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("doc.txt", "hello")
        zf.writestr("__MACOSX/._doc.txt", "junk")
        zf.writestr(".DS_Store", "junk")
        link_info = zipfile.ZipInfo("evil_link")
        link_info.external_attr = (0o120777 << 16)
        zf.writestr(link_info, "/etc/passwd")

    dest = tmp_path / "out"
    extracted = safe_extract_zip(zpath, dest, {"max_zip_members": 10, "max_zip_uncompressed_mb": 10})
    assert [p.name for p in extracted] == ["doc.txt"]

    # Uncompressed size limit (zip bomb protection)
    with pytest.raises(ValueError, match="max_zip_uncompressed_mb"):
        safe_extract_zip(zpath, tmp_path / "out2", {"max_zip_members": 10, "max_zip_uncompressed_mb": 0.000001})

    # Member count limit
    many = tmp_path / "many.zip"
    with zipfile.ZipFile(many, "w") as zf:
        for i in range(4):
            zf.writestr(f"f{i}.txt", "x")
    with pytest.raises(ValueError, match="limit is 2"):
        safe_extract_zip(many, tmp_path / "out3", {"max_zip_members": 2})


def test_model_and_file_type_validators():
    assert resolve_whisper_model("tiny", {"allowed_models": ["tiny", "base"]}) == "tiny"
    assert resolve_whisper_model(None, {"allowed_models": ["tiny", "base"]}) == "base"
    with pytest.raises(ValueError):
        resolve_whisper_model("/etc/passwd", {"allowed_models": ["tiny", "base"]})

    assert validate_tts_model_name("piper/en_US-lessac-medium") == "piper/en_US-lessac-medium"
    assert validate_tts_model_name("kokoro/en-us/af_bella") == "kokoro/en-us/af_bella"
    with pytest.raises(ValueError):
        validate_tts_model_name("piper/../../etc/passwd")
    with pytest.raises(ValueError):
        validate_tts_model_name("unknown/voice")

    assert validate_file_type("photo.JPG", {".jpg", ".png"}) is True
    assert validate_file_type("script.sh", {".jpg", ".png"}) is False
    assert validate_file_type("anything.xyz", set()) is True


def test_validate_and_build_command_prevents_argument_injection():
    argv = validate_and_build_command(
        "pandoc {input} -o {output}",
        {"input": "/tmp/file with spaces; rm -rf /.md", "output": "/tmp/out.pdf"},
    )
    assert argv == ["pandoc", "/tmp/file with spaces; rm -rf /.md", "-o", "/tmp/out.pdf"]

    with pytest.raises(ValueError, match="disallowed placeholders"):
        validate_and_build_command("pandoc {evil} {input}", {"input": "a.md"})


def test_csrf_helper_and_security_headers(load_app):
    assert is_csrf_safe("GET", Headers({"host": "app.local", "origin": "https://evil.test"}), None, []) is True
    assert is_csrf_safe("POST", Headers({"host": "app.local"}), None, []) is True
    assert is_csrf_safe("POST", Headers({"host": "app.local", "origin": "null"}), None, []) is False
    assert is_csrf_safe("POST", Headers({"host": "app.local", "origin": "https://evil.test"}), None, []) is False
    assert is_csrf_safe("POST", Headers({"host": "app.local:80", "origin": "http://app.local"}), None, []) is True
    assert is_csrf_safe(
        "POST",
        Headers({"host": "internal:8000", "origin": "https://files.example.com"}),
        "https://files.example.com",
        [],
    ) is True

    app_main, _ = load_app(local_only=True)
    with TestClient(app_main.app, base_url="http://testserver") as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "SAMEORIGIN"
        assert "default-src 'self'" in resp.headers["content-security-policy"]

        blocked = client.post(
            "/settings/save",
            json={},
            headers={"Origin": "https://evil.example"},
        )
        assert blocked.status_code == 403


def test_callback_url_validation_and_webhook_delivery(tmp_path):
    # Path prefix boundaries & host spoofing protection
    allowed = ["https://n8n.example.com/webhook", "hooks.internal:5678"]
    assert is_allowed_callback_url("https://n8n.example.com/webhook", allowed) is True
    assert is_allowed_callback_url("https://n8n.example.com/webhook/abc", allowed) is True
    assert is_allowed_callback_url("https://n8n.example.com/webhook-evil", allowed) is False
    assert is_allowed_callback_url("https://n8n.example.com/other", allowed) is False
    assert is_allowed_callback_url("http://n8n.example.com/webhook", allowed) is False
    assert is_allowed_callback_url("https://hooks.internal:5678/cb", allowed) is True
    assert is_allowed_callback_url("https://hooks.internal.evil.com/cb", allowed) is False
    assert is_allowed_callback_url("file:///etc/passwd", ["file:///"]) is False

    # Subpath-preserving download_url & empty app_public_url fallback
    assert build_download_url("out.pdf", "https://example.com/fw/", "http://internal:8000/") == "https://example.com/fw/download/out.pdf"
    assert build_download_url("out.pdf", "", "http://files.lan:8000/") == "http://files.lan:8000/download/out.pdf"

    # End-to-end webhook retry & payload check (with follow_redirects=False)
    engine, session_local = create_engine_and_session(f"sqlite:///{tmp_path / 'wh.db'}")
    Base.metadata.create_all(bind=engine)
    db = session_local()
    create_job(
        db,
        JobCreate(
            id="wh-1",
            user_id="u1",
            task_type="conversion",
            original_filename="doc.md",
            input_filepath="/tmp/doc.md",
            processed_filepath="/app/processed/doc_wh-1.pdf",
            callback_url="https://n8n.example.com/webhook/done",
        ),
    )
    mark_job_as_completed(db, "wh-1")
    db.close()

    calls = []
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append({"url": str(request.url), "headers": dict(request.headers), "json": json.loads(request.content)})
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200)

    transport = httpx.MockTransport(handler)
    send_webhook_notification(
        "wh-1",
        {
            "app_settings": {"app_public_url": ""},
            "webhook_settings": {"enabled": True, "callback_bearer_token": "tok-abc"},
        },
        "https://files.example.com/fw/",
        session_local,
        sleep_fn=lambda _s: None,
        client_factory=lambda: httpx.Client(transport=transport),
    )
    assert len(calls) == 2
    assert calls[1]["headers"]["authorization"] == "Bearer tok-abc"
    assert calls[1]["json"]["download_url"] == "https://files.example.com/fw/download/doc_wh-1.pdf"


def test_disk_space_guard_and_rate_limiter(tmp_path, load_app, monkeypatch):
    # RateLimiter sliding window unit test
    limiter = RateLimiter(max_requests=2, window_seconds=60)
    assert limiter.check("1.2.3.4", now=100.0) == (True, 0)
    assert limiter.check("1.2.3.4", now=101.0) == (True, 0)
    allowed, retry = limiter.check("1.2.3.4", now=102.0)
    assert allowed is False and retry >= 58
    assert limiter.check("1.2.3.4", now=161.0) == (True, 0)
    # Disabled when max_requests == 0
    assert RateLimiter(0, 60).check("1.2.3.4") == (True, 0)

    # Free disk space guard raises when below threshold
    monkeypatch.setattr("filewizard.security.shutil.disk_usage", lambda _p: type("U", (), {"free": 100 * 1024 * 1024})())
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        check_free_disk_space([tmp_path], 512)
    check_free_disk_space([tmp_path], 0)  # disabled

    # Integration: /upload/chunk returns 507 when disk is low
    app_main, _ = load_app(local_only=True, extra_env={"MIN_FREE_DISK_MB": "512"})
    with TestClient(app_main.app, base_url="http://testserver") as client:
        resp = client.post(
            "/upload/chunk",
            data={"upload_id": "upload_12345678", "chunk_number": "0"},
            files={"chunk": ("doc.txt", b"hello", "text/plain")},
            headers={"Origin": "http://testserver"},
        )
        assert resp.status_code == 507

    # Integration: /login returns 429 with Retry-After after RATE_LIMIT_AUTH_PER_MIN
    app_oidc, _ = load_app(local_only=False, extra_env={"RATE_LIMIT_AUTH_PER_MIN": "2"})
    with TestClient(app_oidc.app, base_url="http://testserver") as client:
        assert client.get("/login", follow_redirects=False).status_code in (302, 307)
        assert client.get("/login", follow_redirects=False).status_code in (302, 307)
        limited = client.get("/login", follow_redirects=False)
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1


def test_whisper_language_validation_and_ui_controls(load_app, monkeypatch):
    assert validate_whisper_language(None) is None
    assert validate_whisper_language("") is None
    assert validate_whisper_language("AUTO") is None
    assert validate_whisper_language("DE") == "de"
    assert validate_whisper_language("yue") == "yue"
    for bad in ("en-US", "english", "../en", "1", "a"):
        with pytest.raises(ValueError, match="Invalid transcription language"):
            validate_whisper_language(bad)

    app_main, _ = load_app(local_only=True)
    dispatched = []
    monkeypatch.setattr(app_main, "run_transcription_task", lambda *args, **kwargs: dispatched.append((args, kwargs)))

    with TestClient(app_main.app, base_url="http://testserver") as client:
        html = client.get("/").text
        assert 'id="main-whisper-language-select"' in html
        assert 'id="dialog-ocr-view"' in html
        assert 'id="dialog-transcribe-view"' in html
        assert 'id="dialog-whisper-language-select"' in html

        bad_resp = client.post(
            "/transcribe-audio",
            data={"model_size": "base", "language": "invalid-lang"},
            files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
            headers={"Origin": "http://testserver"},
        )
        assert bad_resp.status_code == 400

        ok_resp = client.post(
            "/transcribe-audio",
            data={"model_size": "base", "language": "DE"},
            files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
            headers={"Origin": "http://testserver"},
        )
        assert ok_resp.status_code == 202
        assert len(dispatched) == 1
        assert dispatched[0][1]["language"] == "de"


