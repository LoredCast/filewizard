"""Authentication, OIDC callback/logout, and reverse-proxy forward-auth routes."""

import logging
from typing import Any, Callable, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from filewizard.auth import (
    _clean_oidc_url,
    compact_session_user,
    external_url,
    fit_session_id_token,
    merge_oidc_user_claims,
)

logger = logging.getLogger(__name__)


def build_auth_router(
    *,
    local_only_mode: bool,
    oauth: Any,
    get_app_config: Callable[[], dict],
    check_oidc_availability: Callable[[], bool],
    get_current_user: Callable[[Request], Optional[dict]],
    is_user_allowed: Callable[[Optional[dict]], bool],
    enforce_auth_rate_limit: Callable[[Request], None],
) -> APIRouter:
    router = APIRouter()

    if not local_only_mode:
        @router.get("/login")
        async def login(request: Request):
            enforce_auth_rate_limit(request)
            if not check_oidc_availability():
                logger.warning("OIDC not available, redirecting to home with error")
                return RedirectResponse(url="/?error=auth_not_configured")
            public_url = get_app_config().get("app_settings", {}).get("app_public_url")
            redirect_uri = external_url(request, "auth", public_url)
            return await oauth.oidc.authorize_redirect(request, redirect_uri)

        @router.get("/auth")
        async def auth(request: Request):
            enforce_auth_rate_limit(request)
            if not check_oidc_availability():
                logger.warning("OIDC not available for authentication")
                raise HTTPException(status_code=401, detail="Authentication system is not properly configured")

            try:
                token = await oauth.oidc.authorize_access_token(request)
                id_token_claims = dict(token.get("userinfo") or {})
                metadata = await oauth.oidc.load_server_metadata()
                userinfo_claims = dict(await oauth.oidc.userinfo(token=token)) if metadata.get("userinfo_endpoint") else {}
                if not userinfo_claims and not id_token_claims:
                    raise RuntimeError("OIDC provider returned neither userinfo nor id_token claims.")
                user = compact_session_user(merge_oidc_user_claims(id_token_claims, userinfo_claims))
                if not user.get("sub"):
                    raise RuntimeError("OIDC user claims are missing 'sub'.")
            except Exception as e:
                logger.error(f"Authentication failed: {e}")
                raise HTTPException(status_code=401, detail="Authentication failed")
            if not is_user_allowed(user):
                logger.warning(f"Login rejected for '{user.get('email')}': not in auth_settings.allowed_users/allowed_domains.")
                request.session.clear()
                raise HTTPException(status_code=403, detail="This account is not allowed to use this service.")
            request.session["user"] = user
            id_token = fit_session_id_token(user, token.get("id_token"))
            if id_token:
                request.session["id_token"] = id_token
            else:
                request.session.pop("id_token", None)
            return RedirectResponse(url="/")

        @router.get("/logout")
        async def logout(request: Request):
            if not check_oidc_availability():
                request.session.clear()
                return RedirectResponse(url="/", status_code=302)

            app_config = get_app_config()
            try:
                # The metadata is fetched lazily; this worker may not have loaded it yet.
                await oauth.oidc.load_server_metadata()
                logout_endpoint = (
                    oauth.oidc.server_metadata.get("end_session_endpoint")
                    or _clean_oidc_url(app_config.get("auth_settings", {}).get("oidc_end_session_endpoint"))
                )
                if not logout_endpoint:
                    request.session.clear()
                    logger.warning("OIDC 'end_session_endpoint' not found. Performing local-only logout.")
                    return RedirectResponse(url="/", status_code=302)

                # RP-initiated logout: providers such as Keycloak require id_token_hint (or client_id)
                # alongside post_logout_redirect_uri.
                post_logout_uri = external_url(
                    request, "get_index", app_config.get("app_settings", {}).get("app_public_url")
                )
                params = {"post_logout_redirect_uri": post_logout_uri}
                id_token = request.session.get("id_token")
                if id_token:
                    params["id_token_hint"] = id_token
                client_id = app_config.get("auth_settings", {}).get("oidc_client_id")
                if client_id:
                    params["client_id"] = client_id
                separator = "&" if "?" in logout_endpoint else "?"
                logout_url = f"{logout_endpoint}{separator}{urlencode(params)}"
            except Exception as e:
                logger.warning(f"Could not determine OIDC logout endpoint: {e}. Performing local-only logout.")
                request.session.clear()
                return RedirectResponse(url="/", status_code=302)

            request.session.clear()
            return RedirectResponse(url=logout_url, status_code=302)

    @router.get("/api/authz/forward-auth")
    async def forward_auth(request: Request):
        enforce_auth_rate_limit(request)
        if local_only_mode:
            raise HTTPException(status_code=404, detail="Not available in LOCAL_ONLY mode.")
        user = get_current_user(request)
        if user:
            identity = str(user.get("email") or user.get("sub") or "")
            return JSONResponse({"authenticated": True, "user": identity}, headers={"X-Auth-User": identity})
        if not check_oidc_availability():
            raise HTTPException(status_code=401, detail="Authentication system is not properly configured")
        public_url = get_app_config().get("app_settings", {}).get("app_public_url")
        redirect_uri = external_url(request, "auth", public_url)
        return await oauth.oidc.authorize_redirect(request, redirect_uri)

    return router
