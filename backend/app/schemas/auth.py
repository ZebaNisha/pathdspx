"""Pydantic schemas for authentication and user accounts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    """User registration payload."""

    email: str = Field(..., min_length=5, max_length=254)
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    """User login payload."""

    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class ForgotPasswordRequest(BaseModel):
    """Password recovery request."""

    email: str = Field(..., min_length=5, max_length=254)


class ResetPasswordRequest(BaseModel):
    """Password reset completion payload."""

    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)


class UserResponse(BaseModel):
    """Public user profile returned to authenticated clients."""

    id: str
    email: str
    full_name: str
    created_at: str


class AuthStatusResponse(BaseModel):
    """Authentication status response."""

    authenticated: bool
    user: UserResponse | None = None
    csrf_token: str | None = None


class ForgotPasswordResponse(BaseModel):
    """Response for password recovery request."""

    status: str
    message: str
    email_delivery_configured: bool
