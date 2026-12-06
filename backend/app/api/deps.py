"""Authentication and CSRF dependencies for FastAPI routes."""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from app.core.security import decode_access_token
from app.schemas.auth import UserResponse


def get_current_user(request: Request) -> UserResponse:
    """Authenticate request via HTTP-only session cookie (or Bearer fallback)."""
    settings = request.app.state.settings
    token = request.cookies.get(settings.session_cookie_name)
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header.split(" ", 1)[1].strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    payload = decode_access_token(
        token=token,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    if payload is None or not request.app.state.service.repo.session_active(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please log in again.",
        )

    user = request.app.state.service.repo.get_user_by_id(str(payload["sub"]))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )

    return UserResponse(
        id=str(user["id"]),
        email=str(user["email"]),
        full_name=str(user["full_name"]),
        created_at=str(user["created_at"]),
    )


def verify_csrf(request: Request) -> None:
    """Enforce double-submit CSRF check when cookie-based session is used."""
    settings = request.app.state.settings
    session_cookie = request.cookies.get(settings.session_cookie_name)
    if not session_cookie:
        return
    csrf_cookie = request.cookies.get(settings.csrf_cookie_name)
    csrf_header = request.headers.get("X-CSRF-Token")
    if not csrf_cookie or not csrf_header or csrf_cookie != csrf_header:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF validation failed.",
        )
