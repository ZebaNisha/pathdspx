"""FastAPI application entrypoint for PathDSP-X."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.auth import router as auth_router
from app.api.routes.predictions import router as predictions_router
from app.api.routes.system import router as system_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging_config import configure_logging
from app.core.rate_limit import SlidingWindowRateLimiter
from app.services.email_service import EmailService
from app.services.prediction_service import PredictionService


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Construct and configure FastAPI app with CORS, auth, rate limiting, and services."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = PredictionService(settings)
        service.startup()
        app.state.settings = settings
        app.state.service = service
        app.state.email_service = EmailService(settings)
        app.state.auth_rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.rate_limit_auth_requests,
            window_seconds=settings.rate_limit_auth_window_seconds,
        )
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "PathDSP-X API for pathway-enriched cancer drug sensitivity prediction "
            "(-log10 IC50 / IC50 uM) and local feature/pathway attributions."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    req_logger = logging.getLogger("pathdsp.http")

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path.startswith("/api/v1/"):
            response.headers["Cache-Control"] = "no-store"
        req_logger.info(
            "req_id=%s method=%s path=%s status=%d latency_ms=%.2f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        return response

    app.include_router(system_router)
    app.include_router(auth_router)
    app.include_router(predictions_router)
    return app


app = create_app()
