"""User-scoped API key management routes (requires an interactive browser session)."""

import logging
import uuid
from typing import Callable, List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from filewizard.auth import generate_api_key, verified_email
from filewizard.db import (
    ApiKeyCreate,
    ApiKeyCreatedSchema,
    ApiKeySchema,
    create_api_key,
    list_api_keys,
    revoke_api_key,
)

logger = logging.getLogger(__name__)

MAX_API_KEYS_PER_USER = 50
MAX_API_KEY_NAME_LENGTH = 80


def build_api_keys_router(
    *,
    get_db: Callable,
    require_user: Callable,
    enforce_api_rate_limit: Callable[[Request], None],
) -> APIRouter:
    router = APIRouter(tags=["API Keys"])

    @router.get("/api/v1/api-keys", response_model=List[ApiKeySchema])
    def get_user_api_keys(
        db: Session = Depends(get_db),
        user: dict = Depends(require_user),
    ):
        """Lists active API keys owned by the signed-in user (never returns raw key values)."""
        return list_api_keys(db, user["sub"])

    @router.post("/api/v1/api-keys", response_model=ApiKeyCreatedSchema, status_code=status.HTTP_201_CREATED)
    def create_user_api_key(
        request: Request,
        payload: ApiKeyCreate,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user),
    ):
        """Creates a new scoped API key for the signed-in user. The raw key is returned once."""
        enforce_api_rate_limit(request)
        name = (payload.name or "").strip()
        if not name or len(name) > MAX_API_KEY_NAME_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"API key name must be between 1 and {MAX_API_KEY_NAME_LENGTH} characters.",
            )
        existing = list_api_keys(db, user["sub"])
        if len(existing) >= MAX_API_KEYS_PER_USER:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Maximum of {MAX_API_KEYS_PER_USER} active API keys reached. Revoke an unused key first.",
            )

        raw_key, key_prefix, key_hash = generate_api_key()
        key_id = uuid.uuid4().hex
        row = create_api_key(
            db,
            key_id=key_id,
            user_id=user["sub"],
            user_email=verified_email(user),
            name=name,
            key_prefix=key_prefix,
            key_hash=key_hash,
        )
        logger.info("User '%s' created API key '%s' (%s...).", user["sub"], name, key_prefix)
        data = ApiKeySchema.model_validate(row).model_dump()
        return ApiKeyCreatedSchema(**data, api_key=raw_key)

    @router.delete("/api/v1/api-keys/{key_id}")
    def delete_user_api_key(
        key_id: str,
        db: Session = Depends(get_db),
        user: dict = Depends(require_user),
    ):
        """Revokes an API key owned by the signed-in user."""
        row = revoke_api_key(db, key_id, user["sub"])
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API key not found.")
        logger.info("User '%s' revoked API key '%s' (%s...).", user["sub"], row.name, row.key_prefix)
        return {"revoked": True, "id": row.id}

    return router
