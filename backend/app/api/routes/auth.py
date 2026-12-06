"""Authentication routes: register, login, logout, session check, password recovery."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.api.deps import get_current_user, verify_csrf
from app.core.rate_limit import rate_limit_auth
from app.core.security import (
    create_access_token,
    generate_csrf_token,
    generate_reset_token,
    hash_password,
    verify_password,
)
from app.schemas.auth import (
    AuthStatusResponse,
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    UserResponse,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


def _set_auth_cookies(response: Response, request: Request, user: dict) -> str:
    settings = request.app.state.settings
    token = create_access_token(
        user_id=str(user["id"]),
        email=str(user["email"]),
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expires_minutes=settings.access_token_expire_minutes,
    )
    csrf_token = generate_csrf_token()
    max_age = settings.access_token_expire_minutes * 60
    request.app.state.service.repo.create_session(token, str(user["id"]), max_age)

    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=csrf_token,
        httponly=False,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        max_age=max_age,
        path="/",
    )
    return csrf_token


@router.post(
    "/register",
    response_model=AuthStatusResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_auth)],
)
def register(payload: RegisterRequest, request: Request, response: Response) -> AuthStatusResponse:
    """Register a new user account and establish an authenticated session."""
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=422, detail="Please provide a valid email address.")

    repo = request.app.state.service.repo
    user = repo.create_user(
        email=email,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
    )
    if user is None:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    csrf_token = _set_auth_cookies(response, request, user)
    return AuthStatusResponse(
        authenticated=True,
        user=UserResponse(
            id=user["id"],
            email=user["email"],
            full_name=user["full_name"],
            created_at=user["created_at"],
        ),
        csrf_token=csrf_token,
    )


@router.post(
    "/login",
    response_model=AuthStatusResponse,
    dependencies=[Depends(rate_limit_auth)],
)
def login(payload: LoginRequest, request: Request, response: Response) -> AuthStatusResponse:
    """Authenticate an existing user and set HTTP-only session cookie."""
    repo = request.app.state.service.repo
    user = repo.get_user_by_email(payload.email.strip().lower())
    if user is None or not verify_password(payload.password, str(user["password_hash"])):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    csrf_token = _set_auth_cookies(response, request, user)
    return AuthStatusResponse(
        authenticated=True,
        user=UserResponse(
            id=str(user["id"]),
            email=str(user["email"]),
            full_name=str(user["full_name"]),
            created_at=str(user["created_at"]),
        ),
        csrf_token=csrf_token,
    )


@router.post("/logout", dependencies=[Depends(verify_csrf)])
def logout(request: Request, response: Response) -> dict[str, str]:
    """Clear session and CSRF cookies."""
    settings = request.app.state.settings
    token = request.cookies.get(settings.session_cookie_name) or request.headers.get("Authorization", "").removeprefix("Bearer ")
    request.app.state.service.repo.revoke_session(token)
    response.delete_cookie(key=settings.session_cookie_name, path="/")
    response.delete_cookie(key=settings.csrf_cookie_name, path="/")
    return {"status": "logged_out"}


@router.get("/me", response_model=AuthStatusResponse)
def current_session(request: Request, user: UserResponse = Depends(get_current_user)) -> AuthStatusResponse:
    """Return current authenticated user profile."""
    settings = request.app.state.settings
    csrf_token = request.cookies.get(settings.csrf_cookie_name)
    return AuthStatusResponse(authenticated=True, user=user, csrf_token=csrf_token)


@router.get("/session", response_model=AuthStatusResponse)
def session_status(request: Request) -> AuthStatusResponse:
    """Return anonymous status on initial page load or after token expiration."""
    try:
        user = get_current_user(request)
    except HTTPException as exc:
        if exc.status_code != 401:
            raise
        return AuthStatusResponse(authenticated=False)
    return current_session(request, user)


@router.post(
    "/forgot-password",
    response_model=ForgotPasswordResponse,
    dependencies=[Depends(rate_limit_auth)],
)
def forgot_password(payload: ForgotPasswordRequest, request: Request) -> ForgotPasswordResponse:
    """Initiate password recovery via configured SMTP provider."""
    email_svc = request.app.state.email_service
    if not email_svc.is_configured:
        return ForgotPasswordResponse(
            status="unavailable",
            message=(
                "Password recovery email delivery is not configured on this server "
                "(PATHDSP_SMTP_HOST / PATHDSP_SMTP_FROM missing). Contact the administrator."
            ),
            email_delivery_configured=False,
        )

    repo = request.app.state.service.repo
    user = repo.get_user_by_email(payload.email.strip().lower())
    if user is not None:
        raw_token = generate_reset_token()
        repo.create_reset_token(str(user["id"]), raw_token, ttl_minutes=30)
        email_svc.send_password_reset(str(user["email"]), raw_token)

    return ForgotPasswordResponse(
        status="accepted",
        message="If an account exists for that email, a password reset link has been sent.",
        email_delivery_configured=True,
    )


@router.post(
    "/reset-password",
    dependencies=[Depends(rate_limit_auth)],
)
def reset_password(payload: ResetPasswordRequest, request: Request) -> dict[str, str]:
    """Complete password reset using a valid single-use reset token."""
    repo = request.app.state.service.repo
    if not repo.reset_password(payload.token, hash_password(payload.new_password)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token is invalid or has expired.",
        )
    return {"status": "password_updated"}
