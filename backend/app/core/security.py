"""Password hashing (Argon2), JWT session tokens, and CSRF helpers."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

_ph = PasswordHasher()


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _ph.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return bool(_ph.verify(password_hash, password))
    except VerifyMismatchError:
        return False
    except Exception:
        return False


def create_access_token(
    user_id: str,
    email: str,
    secret_key: str,
    algorithm: str = "HS256",
    expires_minutes: int = 1440,
) -> str:
    """Create a signed JWT session token."""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": user_id,
        "jti": secrets.token_urlsafe(24),
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret_key, algorithm=algorithm)


def decode_access_token(
    token: str,
    secret_key: str,
    algorithm: str = "HS256",
) -> dict[str, Any] | None:
    """Decode and validate a JWT session token; returns None if invalid/expired."""
    try:
        data = jwt.decode(token, secret_key, algorithms=[algorithm])
        if not isinstance(data, dict) or not data.get("sub"):
            return None
        return data
    except jwt.PyJWTError:
        return None


def generate_csrf_token() -> str:
    """Generate a cryptographically random CSRF token."""
    return secrets.token_urlsafe(24)


def generate_reset_token() -> str:
    """Generate a single-use password reset token."""
    return secrets.token_urlsafe(32)
