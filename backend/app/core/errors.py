"""Domain errors and centralized FastAPI exception handlers."""

from __future__ import annotations

import logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("pathdsp.errors")


class FeatureValidationError(Exception):
    """Raised when required molecular or omics features are missing or invalid."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class PredictionNotFoundError(Exception):
    """Raised when a requested prediction ID does not exist."""

    def __init__(self, prediction_id: str) -> None:
        super().__init__(f"Prediction {prediction_id!r} not found.")
        self.prediction_id = prediction_id


class ModelUnavailableError(Exception):
    """Raised when the requested ML model mode cannot serve inference."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized exception handlers on the FastAPI app."""

    @app.exception_handler(RequestValidationError)
    async def _handle_invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Keep field-level diagnostics without echoing passwords, tokens or NaN input.
        errors = [
            {"loc": error["loc"], "type": error["type"], "msg": error["msg"]}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(FeatureValidationError)
    async def _handle_feature_error(_: Request, exc: FeatureValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": "FEATURE_VALIDATION_ERROR"},
        )

    @app.exception_handler(PredictionNotFoundError)
    async def _handle_not_found(_: Request, exc: PredictionNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": f"Prediction '{exc.prediction_id}' not found.", "code": "NOT_FOUND"},
        )

    @app.exception_handler(ModelUnavailableError)
    async def _handle_model_error(_: Request, exc: ModelUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": exc.message, "code": "MODEL_UNAVAILABLE"},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "code": "INTERNAL_ERROR"},
        )
