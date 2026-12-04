"""FastAPI application entrypoint for PathDSP-X."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.predictions import router as predictions_router
from app.api.routes.system import router as system_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging_config import configure_logging
from app.services.prediction_service import PredictionService


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Construct and configure FastAPI app with CORS, routes, and services."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = PredictionService(settings)
        service.startup()
        app.state.service = service
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "API for pathway-enriched cancer drug sensitivity prediction (-log10 IC50 / IC50 uM) "
            "and modality-level / pathway-level attributions."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(system_router)
    app.include_router(predictions_router)
    return app


app = create_app()
