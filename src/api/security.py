"""API key authentication for administrative endpoints."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from src.config import settings


def verify_admin_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    """Validate X-API-Key header against ADMIN_API_KEY using constant-time comparison."""
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return x_api_key
