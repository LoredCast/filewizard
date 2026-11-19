"""Settings UI and configuration save routes."""

import copy
import logging
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx
import yaml
from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse

from filewizard.auth import PLACEHOLDER_OIDC_URLS, oidc_pkce_enabled
from filewizard.settings import (
    SECRET_SETTINGS,
    deep_merge,
    drop_blank_secrets,
    preprocess_settings_for_saving,
)

logger = logging.getLogger(__name__)


def build_settings_router(
    *,
    templates: Any,
    local_only_mode: bool,
    allow_command_edits: bool,
    get_app_config: Callable[[], dict],
    get_paths: Callable[[], Any],
    get_unavailable_tools: Callable[[], dict],
    get_current_user: Callable[[Request], Optional[dict]],
    is_admin: Callable[[Request], bool],
    require_admin: Callable,
    installed_ocr_languages: Callable[[], List[str]],
    validate_settings_payload: Callable[[dict], List[str]],
    load_app_config: Callable[[], None],
    configure_oidc: Callable[[], None],
) -> APIRouter:
    router = APIRouter()

    @router.get("/settings")
    async def get_settings_page(request: Request):
        """Settings page: configuration for admins, history management for every user."""
        user = get_current_user(request)
        if not user:
            return RedirectResponse(url="/", status_code=302)
        admin_status = is_admin(request)
        context = {
            "config": {},
            "config_source": "",
            "secrets_set": {},
            "user": user,
            "is_admin": admin_status,
            "local_only_mode": local_only_mode,
            "allow_command_edits": allow_command_edits,
            "unavailable_tools": get_unavailable_tools(),
            "ocr_languages": await run_in_threadpool(installed_ocr_languages),
        }
        if not admin_status:
            return templates.TemplateResponse(request, "settings.html", context)

        paths = get_paths()
        # Deep copy: the normalization below must not mutate the live configuration.
        current_config = copy.deepcopy(get_app_config())
        secrets_set = {}
        for section, key in SECRET_SETTINGS:
            section_data = current_config.setdefault(section, {})
            secrets_set[key] = bool(section_data.get(key))
            section_data[key] = ""

        # Ensure all required nested dictionaries exist
        current_config.setdefault("app_settings", {})
        current_config.setdefault("auth_settings", {})
        current_config["auth_settings"]["oidc_pkce"] = oidc_pkce_enabled(current_config["auth_settings"])
        current_config.setdefault("transcription_settings", {}).setdefault("whisper", {})
        current_config.setdefault("tts_settings", {}).setdefault("piper", {}).setdefault("synthesis_config", {})
        current_config.setdefault("conversion_tools", {})
        current_config.setdefault("ocr_settings", {}).setdefault("ocrmypdf", {})

        # Fix potential format issues in conversion tools - ensure 'formats' is always a dict
        for _tool_id, tool_config in current_config.get("conversion_tools", {}).items():
            if "formats" in tool_config:
                formats_data = tool_config["formats"]
                if isinstance(formats_data, list):
                    formats_dict = {}
                    for item in formats_data:
                        if isinstance(item, str) and ":" in item:
                            parts = item.split(":", 1)
                            key = parts[0].strip()
                            value = parts[1].strip() if len(parts) > 1 else ""
                            if key:
                                formats_dict[key] = value
                    tool_config["formats"] = formats_dict
                elif not isinstance(formats_data, dict):
                    tool_config["formats"] = {}

        config_source = "none"
        if paths.SETTINGS_FILE.exists():
            config_source = str(paths.SETTINGS_FILE.name)
        elif paths.DEFAULT_SETTINGS_FILE.exists():
            config_source = str(paths.DEFAULT_SETTINGS_FILE.name)

        context.update({"config": current_config, "config_source": config_source, "secrets_set": secrets_set})
        return templates.TemplateResponse(request, "settings.html", context)

    @router.post("/settings/save")
    async def save_settings(
        request: Request,
        new_config_from_ui: Dict = Body(...),
        admin: bool = Depends(require_admin),
    ):
        """Safely updates settings.yml by merging UI changes with the existing file."""
        paths = get_paths()
        tmp_path = paths.SETTINGS_FILE.with_suffix(".tmp")
        user = get_current_user(request)
        try:
            if not new_config_from_ui:
                if paths.SETTINGS_FILE.exists():
                    paths.SETTINGS_FILE.unlink()
                    logger.info(f"Admin '{user.get('email')}' reverted to default settings.")
                load_app_config()
                configure_oidc()
                return JSONResponse({"message": "Settings reverted to default."})

            processed_config = preprocess_settings_for_saving(new_config_from_ui)
            drop_blank_secrets(processed_config)
            errors = validate_settings_payload(processed_config)
            if errors:
                logger.warning(f"Rejected settings update from admin '{user.get('email')}': {errors}")
                raise HTTPException(status_code=400, detail=" ".join(errors[:10]))

            try:
                with paths.SETTINGS_FILE.open("r", encoding="utf8") as f:
                    current_config_on_disk = yaml.safe_load(f) or {}
            except FileNotFoundError:
                current_config_on_disk = {}

            merged_config = deep_merge(processed_config, current_config_on_disk)

            with tmp_path.open("w", encoding="utf8") as f:
                yaml.safe_dump(merged_config, f, default_flow_style=False, sort_keys=False, width=float("inf"))

            tmp_path.replace(paths.SETTINGS_FILE)
            logger.info(f"Admin '{user.get('email')}' updated settings.yml.")
            load_app_config()
            configure_oidc()
            return JSONResponse({"message": "Settings saved successfully."})

        except HTTPException:
            raise
        except Exception as e:
            logger.exception(f"Failed to update settings for admin '{user.get('email')}'")
            if tmp_path.exists():
                tmp_path.unlink()
            raise HTTPException(status_code=500, detail=f"Could not save settings.yml: {e}")

    @router.post("/settings/test-oidc")
    async def test_oidc_connection(
        payload: Optional[Dict[str, Any]] = Body(default=None),
        admin: bool = Depends(require_admin),
    ):
        """Fetches an OIDC discovery document and reports endpoints and PKCE S256 support."""
        raw_url = ""
        if isinstance(payload, dict) and "oidc_server_metadata_url" in payload:
            raw_url = str(payload.get("oidc_server_metadata_url") or "").strip()
        if not raw_url:
            raw_url = str(get_app_config().get("auth_settings", {}).get("oidc_server_metadata_url") or "").strip()
        if not raw_url:
            raise HTTPException(status_code=400, detail="Server Metadata URL is required.")
        if raw_url in PLACEHOLDER_OIDC_URLS:
            raise HTTPException(
                status_code=400,
                detail="Replace the example placeholder URL with your identity provider's discovery URL.",
            )
        parsed = urlparse(raw_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise HTTPException(status_code=400, detail="Server Metadata URL must be a valid http(s) URL.")

        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
                response = await client.get(raw_url, headers={"Accept": "application/json"})
        except httpx.RequestError as exc:
            return JSONResponse({"ok": False, "error": f"Could not reach OIDC metadata URL: {exc}"})

        if response.status_code != 200:
            return JSONResponse(
                {
                    "ok": False,
                    "error": f"OIDC metadata URL returned HTTP {response.status_code}.",
                }
            )

        try:
            doc = response.json()
        except ValueError:
            return JSONResponse({"ok": False, "error": "OIDC metadata URL did not return valid JSON."})

        if not isinstance(doc, dict):
            return JSONResponse({"ok": False, "error": "OIDC metadata response must be a JSON object."})

        missing = [k for k in ("issuer", "authorization_endpoint", "token_endpoint") if not doc.get(k)]
        if missing:
            return JSONResponse(
                {
                    "ok": False,
                    "error": f"Discovery document is missing required field(s): {', '.join(missing)}.",
                }
            )

        methods = doc.get("code_challenge_methods_supported")
        methods_list = [str(m) for m in methods] if isinstance(methods, list) else []
        return JSONResponse(
            {
                "ok": True,
                "issuer": str(doc.get("issuer")),
                "authorization_endpoint": str(doc.get("authorization_endpoint")),
                "token_endpoint": str(doc.get("token_endpoint")),
                "userinfo_endpoint": doc.get("userinfo_endpoint") or None,
                "end_session_endpoint": doc.get("end_session_endpoint") or None,
                "code_challenge_methods_supported": methods_list,
                "pkce_s256_supported": "S256" in methods_list,
            }
        )

    return router
