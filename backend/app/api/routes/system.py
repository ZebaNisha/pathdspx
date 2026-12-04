"""System routes: health and metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.prediction import HealthResponse, MetadataResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    """Return backend health and model load status."""
    return request.app.state.service.get_health()


@router.get("/api/v1/metadata", response_model=MetadataResponse, tags=["Metadata"])
def metadata(request: Request) -> MetadataResponse:
    """Return supported drugs, cell lines, pathway counts, and feature block metadata."""
    return request.app.state.service.get_metadata()
