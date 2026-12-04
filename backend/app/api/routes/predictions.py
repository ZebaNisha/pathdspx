"""Prediction and history API routes."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.schemas.prediction import (
    PredictRequest,
    PredictionRecordSummary,
    PredictionResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Predictions"])


@router.post("/predict", response_model=PredictionResponse)
def create_prediction(payload: PredictRequest, request: Request) -> PredictionResponse:
    """Predict drug sensitivity (-log10 IC50), IC50 (uM), and feature/pathway attributions."""
    return request.app.state.service.predict(payload)


@router.get("/predictions", response_model=list[PredictionRecordSummary])
def list_predictions(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
) -> list[PredictionRecordSummary]:
    """Return recent prediction history records."""
    return request.app.state.service.list_predictions(limit=limit)


@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
def get_prediction(prediction_id: str, request: Request) -> PredictionResponse:
    """Retrieve a stored prediction and explanation by ID."""
    return request.app.state.service.get_prediction(prediction_id)
