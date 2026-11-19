"""Tests for user-scoped revocable API keys and headless API authentication."""

import os
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from conftest import MockOIDCProvider
from filewizard.auth import generate_api_key, hash_api_key, is_api_key_token
from filewizard.db import JobCreate, create_job, mark_job_as_completed


def _login_client(client: TestClient, provider: MockOIDCProvider) -> None:
    login_resp = client.get("/login", follow_redirects=False)
    assert login_resp.status_code == 302
    code, state = provider.issue_code_from_authorize_url(login_resp.headers["location"])
    auth_resp = client.get(f"/auth?code={code}&state={state}", follow_redirects=False)
    assert auth_resp.status_code == 307


def test_api_key_generation_helpers():
    raw, prefix, digest = generate_api_key()
    assert raw.startswith("fw_")
    assert prefix == raw[:12]
    assert digest == hash_api_key(raw)
    assert is_api_key_token(raw) is True
    assert is_api_key_token("eyJhbGciOi...") is False
    assert is_api_key_token("fw_short") is False


def test_api_key_lifecycle_headers_and_revocation(load_app, patch_oidc_transport):
    app_main, settings_file = load_app(local_only=False)
    provider = MockOIDCProvider(require_pkce=True)
    patch_oidc_transport(provider)

    settings_file.write_text(
        yaml.safe_dump(
            {
                "auth_settings": {
                    "oidc_client_id": provider.client_id,
                    "oidc_client_secret": provider.client_secret,
                    "oidc_server_metadata_url": provider.metadata_url,
                    "admin_users": ["admin@example.com"],
                },
                "webhook_settings": {
                    "enabled": True,
                    "allowed_callback_urls": ["https://n8n.example.com/webhook"],
                },
            }
        ),
        encoding="utf8",
    )

    with TestClient(app_main.app, base_url="http://testserver") as browser:
        # Unauthenticated cannot manage keys
        assert browser.get("/api/v1/api-keys").status_code == 401
        assert browser.post("/api/v1/api-keys", json={"name": "bot"}).status_code == 401

        _login_client(browser, provider)

        # Validation rejects blank names
        assert browser.post(
            "/api/v1/api-keys",
            json={"name": "   "},
            headers={"Origin": "http://testserver"},
        ).status_code == 400

        # Create an API key via signed-in browser session
        created = browser.post(
            "/api/v1/api-keys",
            json={"name": "n8n workflow"},
            headers={"Origin": "http://testserver"},
        )
        assert created.status_code == 201
        payload = created.json()
        raw_key = payload["api_key"]
        key_id = payload["id"]
        assert raw_key.startswith("fw_")
        assert payload["key_prefix"] == raw_key[:12]
        assert payload["name"] == "n8n workflow"

        # Listing never exposes raw key or hash
        listed = browser.get("/api/v1/api-keys").json()
        assert len(listed) == 1
        assert listed[0]["id"] == key_id
        assert "api_key" not in listed[0]
        assert "key_hash" not in listed[0]

        # Seed a completed job owned by this user for download/status checks
        out_file = Path(app_main.PATHS.PROCESSED_DIR) / "result_api1.txt"
        out_file.write_text("hello world", encoding="utf8")
        db = app_main.SessionLocal()
        try:
            create_job(
                db,
                JobCreate(
                    id="api1",
                    user_id="user-123",
                    task_type="transcription",
                    original_filename="clip.mp3",
                    input_filepath=str(Path(app_main.PATHS.UPLOADS_DIR) / "clip.mp3"),
                    processed_filepath=str(out_file),
                ),
            )
            mark_job_as_completed(db, "api1", output_filepath_str=str(out_file), preview="hello world")
        finally:
            db.close()

        # Headless client (no session cookies) works with both Bearer and X-API-Key
        with TestClient(app_main.app, base_url="http://testserver") as api_client:
            bearer_hdr = {"Authorization": f"Bearer {raw_key}"}
            xkey_hdr = {"X-API-Key": raw_key}

            assert api_client.get("/api/v1/supported-formats/.pdf", headers=bearer_hdr).status_code == 200
            assert api_client.get("/api/v1/supported-formats/.pdf", headers=xkey_hdr).status_code == 200

            dl = api_client.get("/download/result_api1.txt", headers=xkey_hdr)
            assert dl.status_code == 200
            assert dl.text == "hello world"

            st = api_client.post("/api/v1/jobs/status", json={"job_ids": ["api1"]}, headers=bearer_hdr)
            assert st.status_code == 200
            assert st.json()[0]["id"] == "api1"

            # Webhook /api/v1/process accepts X-API-Key (fails validation at 400 on bad task_type after auth passes)
            proc = api_client.post(
                "/api/v1/process",
                data={"task_type": "unknown", "callback_url": "https://n8n.example.com/webhook/1"},
                files={"file": ("note.txt", b"hi", "text/plain")},
                headers=xkey_hdr,
            )
            assert proc.status_code == 400

            # Principle of least privilege: API keys cannot mint/list/revoke API keys
            assert api_client.get("/api/v1/api-keys", headers=bearer_hdr).status_code == 401
            assert api_client.post("/api/v1/api-keys", json={"name": "escalate"}, headers=xkey_hdr).status_code == 401
            assert api_client.delete(f"/api/v1/api-keys/{key_id}", headers=xkey_hdr).status_code == 401

            # Invalid X-API-Key returns 401 cleanly
            assert api_client.get("/api/v1/supported-formats/.pdf", headers={"X-API-Key": "bogus"}).status_code == 401

        # last_used_at was populated
        listed_after = browser.get("/api/v1/api-keys").json()
        assert listed_after[0]["last_used_at"] is not None

        # Revoke the key -> immediately returns 401
        rev = browser.delete(f"/api/v1/api-keys/{key_id}", headers={"Origin": "http://testserver"})
        assert rev.status_code == 200
        assert rev.json() == {"revoked": True, "id": key_id}
        assert browser.get("/api/v1/api-keys").json() == []

        with TestClient(app_main.app, base_url="http://testserver") as api_client:
            assert api_client.get("/api/v1/supported-formats/.pdf", headers={"X-API-Key": raw_key}).status_code == 401
            assert api_client.get(
                "/api/v1/supported-formats/.pdf",
                headers={"Authorization": f"Bearer {raw_key}"},
            ).status_code == 401


def test_api_key_respects_user_isolation_and_allowlist_revocation(load_app, patch_oidc_transport):
    app_main, settings_file = load_app(local_only=False)
    provider = MockOIDCProvider(require_pkce=True)
    patch_oidc_transport(provider)

    settings_file.write_text(
        yaml.safe_dump(
            {
                "auth_settings": {
                    "oidc_client_id": provider.client_id,
                    "oidc_client_secret": provider.client_secret,
                    "oidc_server_metadata_url": provider.metadata_url,
                    "allowed_users": ["alice@example.com", "bob@example.com"],
                }
            }
        ),
        encoding="utf8",
    )

    with TestClient(app_main.app, base_url="http://testserver") as alice:
        provider.userinfo_payload = {"sub": "alice-sub", "email": "alice@example.com", "email_verified": True, "name": "Alice"}
        _login_client(alice, provider)
        alice_key = alice.post(
            "/api/v1/api-keys",
            json={"name": "alice-key"},
            headers={"Origin": "http://testserver"},
        ).json()

        # Bob cannot see or revoke Alice's key
        with TestClient(app_main.app, base_url="http://testserver") as bob:
            provider.userinfo_payload = {"sub": "bob-sub", "email": "bob@example.com", "email_verified": True, "name": "Bob"}
            _login_client(bob, provider)
            assert bob.get("/api/v1/api-keys").json() == []
            assert bob.delete(
                f"/api/v1/api-keys/{alice_key['id']}",
                headers={"Origin": "http://testserver"},
            ).status_code == 404

        # Alice's key works while she is on allowed_users
        with TestClient(app_main.app, base_url="http://testserver") as api_client:
            assert api_client.get(
                "/api/v1/supported-formats/.pdf",
                headers={"X-API-Key": alice_key["api_key"]},
            ).status_code == 200

            # Remove Alice from allowed_users -> hot reload immediately blocks her API key with 403
            cfg = yaml.safe_load(settings_file.read_text(encoding="utf8"))
            cfg["auth_settings"]["allowed_users"] = ["bob@example.com"]
            settings_file.write_text(yaml.safe_dump(cfg), encoding="utf8")
            st = settings_file.stat()
            os.utime(settings_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

            assert api_client.get(
                "/api/v1/supported-formats/.pdf",
                headers={"X-API-Key": alice_key["api_key"]},
            ).status_code == 403
