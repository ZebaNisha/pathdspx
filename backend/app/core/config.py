"""Environment-based configuration for the PathDSP-X backend."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str
    app_version: str
    environment: str
    model_mode: str
    model_path: Path
    drug_store_path: Path
    cell_store_path: Path
    metadata_path: Path
    database_url: str
    database_path: Path
    cors_origins: tuple[str, ...]
    log_level: str
    jwt_secret_key: str
    jwt_algorithm: str
    access_token_expire_minutes: int
    session_cookie_name: str
    csrf_cookie_name: str
    cookie_secure: bool
    cookie_samesite: str
    smtp_host: str | None
    smtp_port: int
    smtp_user: str | None
    smtp_password: str | None
    smtp_from: str | None
    frontend_base_url: str
    rate_limit_auth_requests: int
    rate_limit_auth_window_seconds: int
    model_url: str | None = None
    model_sha256: str | None = None


def _parse_origins(raw: str) -> tuple[str, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(items) if items else ("http://localhost:5173", "http://127.0.0.1:5173")


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache application settings from environment."""
    backend_root = Path(__file__).resolve().parents[2]
    repo_root = backend_root.parent

    default_model = repo_root / "results_ex" / "models" / "C3_s2_11_f0.pt"
    if not default_model.is_file():
        alt_model = repo_root / "models" / "C3_s2_11_f0.pt"
        if alt_model.is_file():
            default_model = alt_model

    db_path = Path(
        os.getenv("PATHDSP_DATABASE_PATH", str(backend_root / "data" / "predictions.db"))
    )
    db_url = os.getenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    env_name = os.getenv("PATHDSP_ENV", "development").lower()
    model_mode = os.getenv("PATHDSP_MODEL_MODE", "real" if env_name == "production" else "auto").lower()
    if model_mode not in {"auto", "demo", "real"} or (env_name == "production" and model_mode != "real"):
        raise ValueError("Set PATHDSP_MODEL_MODE to real in production, or auto/real/demo in development.")
    raw_secret = os.getenv("PATHDSP_JWT_SECRET", "").strip()
    if env_name == "production":
        if len(raw_secret) < 32 or raw_secret.startswith(("change-this", "replace-with")):
            raise RuntimeError(
                "PATHDSP_JWT_SECRET must be set to a strong (>=32 char) secret when PATHDSP_ENV=production."
            )
        secret = raw_secret
    else:
        secret = raw_secret or secrets.token_urlsafe(32)

    return Settings(
        app_name=os.getenv("PATHDSP_APP_NAME", "PathDSP-X Research API"),
        app_version=os.getenv("PATHDSP_APP_VERSION", "2.0.0"),
        environment=env_name,
        model_mode=model_mode,
        model_path=Path(os.getenv("PATHDSP_MODEL_PATH", str(default_model))),
        drug_store_path=Path(
            os.getenv("PATHDSP_DRUG_STORE_PATH", str(backend_root / "data" / "drug_store.parquet"))
        ),
        cell_store_path=Path(
            os.getenv("PATHDSP_CELL_STORE_PATH", str(backend_root / "data" / "cell_store.parquet"))
        ),
        metadata_path=Path(
            os.getenv("PATHDSP_METADATA_PATH", str(backend_root / "data" / "metadata.json"))
        ),
        database_url=db_url,
        database_path=db_path,
        cors_origins=_parse_origins(
            os.getenv(
                "PATHDSP_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            )
        ),
        log_level=os.getenv("PATHDSP_LOG_LEVEL", "INFO").upper(),
        jwt_secret_key=secret,
        jwt_algorithm="HS256",
        access_token_expire_minutes=int(os.getenv("PATHDSP_TOKEN_EXPIRE_MINUTES", "1440")),
        session_cookie_name=os.getenv("PATHDSP_SESSION_COOKIE", "pathdspx_session"),
        csrf_cookie_name=os.getenv("PATHDSP_CSRF_COOKIE", "pathdspx_csrf"),
        cookie_secure=_parse_bool(os.getenv("PATHDSP_COOKIE_SECURE"), default=(env_name == "production")),
        cookie_samesite=os.getenv("PATHDSP_COOKIE_SAMESITE", "lax"),
        smtp_host=os.getenv("PATHDSP_SMTP_HOST") or None,
        smtp_port=int(os.getenv("PATHDSP_SMTP_PORT", "587")),
        smtp_user=os.getenv("PATHDSP_SMTP_USER") or None,
        smtp_password=os.getenv("PATHDSP_SMTP_PASSWORD") or None,
        smtp_from=os.getenv("PATHDSP_SMTP_FROM") or None,
        frontend_base_url=os.getenv("PATHDSP_FRONTEND_URL", "http://localhost:5173"),
        rate_limit_auth_requests=int(os.getenv("PATHDSP_AUTH_RATE_LIMIT", "10")),
        rate_limit_auth_window_seconds=int(os.getenv("PATHDSP_AUTH_RATE_WINDOW", "60")),
        model_url=(os.getenv("PATHDSP_MODEL_URL") or "").strip() or None,
        model_sha256=(os.getenv("PATHDSP_MODEL_SHA256") or "").strip().lower() or None,
    )
