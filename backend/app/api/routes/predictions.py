"""Prediction and history API routes (strictly authenticated and user-scoped)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import get_current_user, verify_csrf
from app.schemas.auth import UserResponse
from app.schemas.prediction import (
    ExplanationPayload,
    PredictRequest,
    PredictionRecordSummary,
    PredictionResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Predictions"])


@router.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_csrf)])
def create_prediction(
    payload: PredictRequest,
    request: Request,
    current_user: UserResponse = Depends(get_current_user),
) -> PredictionResponse:
    """Predict drug sensitivity (-log10 IC50), IC50 (uM), and feature/pathway attributions."""
    return request.app.state.service.predict(payload, user_id=current_user.id)


@router.get("/predictions", response_model=list[PredictionRecordSummary])
def list_predictions(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
    current_user: UserResponse = Depends(get_current_user),
) -> list[PredictionRecordSummary]:
    """Return recent prediction history records owned by the authenticated user."""
    return request.app.state.service.list_predictions(user_id=current_user.id, limit=limit)


@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
def get_prediction(
    prediction_id: str,
    request: Request,
    current_user: UserResponse = Depends(get_current_user),
) -> PredictionResponse:
    """Retrieve a stored prediction and explanation owned by the authenticated user."""
    return request.app.state.service.get_prediction(prediction_id, user_id=current_user.id)


@router.get("/predictions/{prediction_id}/explanation", response_model=ExplanationPayload)
def get_prediction_explanation(
    prediction_id: str,
    request: Request,
    current_user: UserResponse = Depends(get_current_user),
) -> ExplanationPayload:
    """Retrieve the explanation payload for a prediction owned by the authenticated user."""
    return request.app.state.service.get_explanation(prediction_id, user_id=current_user.id)


@router.delete("/predictions/{prediction_id}", dependencies=[Depends(verify_csrf)])
def delete_prediction(
    prediction_id: str,
    request: Request,
    current_user: UserResponse = Depends(get_current_user),
) -> dict[str, str]:
    """Delete a prediction owned by the authenticated user."""
    request.app.state.service.delete_prediction(prediction_id, user_id=current_user.id)
    return {"status": "deleted", "prediction_id": prediction_id}
