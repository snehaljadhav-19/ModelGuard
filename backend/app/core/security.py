"""Environment-aware authentication guard for mutating endpoints."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header

from app.core.config import Settings, get_settings
from app.core.errors import AppError


def extract_bearer_or_header_token(
    x_modelguard_token: str | None,
    authorization: str | None,
) -> str:
    if x_modelguard_token and x_modelguard_token.strip():
        return x_modelguard_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def require_admin_access(
    settings: Annotated[Settings, Depends(get_settings)],
    x_modelguard_token: Annotated[str | None, Header(alias="X-ModelGuard-Token")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> str:
    """Authorize mutating API actions.

    - In localhost development with MODELGUARD_ADMIN_TOKEN unset: allowed for local usability,
      returning actor identifier "local-dev".
    - Whenever MODELGUARD_ADMIN_TOKEN is configured or outside localhost dev: requires a
      constant-time verified token via X-ModelGuard-Token or Authorization: Bearer <token>.
    """
    if not settings.auth_required:
        return "local-dev"

    expected = settings.modelguard_admin_token.strip()
    if not expected:
        raise AppError(
            code="AUTH_NOT_CONFIGURED",
            message="Server requires MODELGUARD_ADMIN_TOKEN for non-local requests.",
            status_code=503,
        )

    provided = extract_bearer_or_header_token(x_modelguard_token, authorization)
    if not provided:
        raise AppError(
            code="UNAUTHORIZED",
            message="Missing authentication token. Provide X-ModelGuard-Token or Bearer token.",
            status_code=401,
        )

    if not secrets.compare_digest(provided, expected):
        raise AppError(
            code="FORBIDDEN",
            message="Invalid authentication token.",
            status_code=403,
        )
    return "admin-token"
