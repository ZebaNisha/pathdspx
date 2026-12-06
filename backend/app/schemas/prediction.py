"""Pydantic schemas for PathDSP-X API requests and responses."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]
    model_loaded: bool
    model_status: Literal["Loaded", "Demo", "Unavailable"]
    model_name: str
    feature_store_loaded: bool
    attribution_backend: str


class FeatureBlockInfo(BaseModel):
    """Feature group dimension descriptor."""

    name: str
    label: str
    count: int
    entity: Literal["drug", "cell"]
    description: str


class MetadataResponse(BaseModel):
    """Supported drugs, cell lines, pathways, and model metadata."""

    project_name: str
    model_status: Literal["Loaded", "Demo", "Unavailable"]
    model_name: str
    checkpoint_config: str | None
    supported_drugs: list[str]
    supported_cells: list[str]
    total_drugs: int
    total_cells: int
    num_cancer_pathways: int
    total_features: int
    feature_blocks: list[FeatureBlockInfo]
    response_scale: str
    response_reference_stats: dict[str, float]


class PredictRequest(BaseModel):
    """Prediction request accepting drug ID, cell line ID, and optional feature overrides."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    drug_id: str = Field(..., min_length=1, max_length=128)
    cell_id: str = Field(..., min_length=1, max_length=128)
    mode: Literal["auto", "real", "demo"] = "auto"
    custom_features: dict[str, FiniteFloat] | None = Field(
        default=None,
        max_length=2000,
        description="Optional custom molecular/omics feature dictionary overriding store lookup.",
    )


class BlockContribution(BaseModel):
    """Aggregated attribution summary for one modality block."""

    block: str
    label: str
    mean_abs_attribution: float
    signed_attribution: float
    share_pct: float
    n_features: int


class PathwayContribution(BaseModel):
    """Pathway-level attribution and raw pathway enrichment score."""

    pathway: str
    block: str
    enrichment_score: float
    attribution: float
    abs_attribution: float
    direction: Literal["increases_sensitivity", "decreases_sensitivity", "neutral"]


class FeatureContribution(BaseModel):
    """Individual feature attribution entry."""

    feature: str
    block: str
    raw_value: float
    scaled_value: float
    attribution: float
    abs_attribution: float
    direction: Literal["increases_sensitivity", "decreases_sensitivity", "neutral"]


class ExplanationPayload(BaseModel):
    """Explanation metadata and breakdown for a single prediction."""

    is_demo: bool
    status: Literal["available", "failed", "demo"] = "available"
    method: str
    error_detail: str | None = None
    caveat: str
    block_contributions: list[BlockContribution]
    top_pathways: list[PathwayContribution]
    top_features: list[FeatureContribution]
    global_top_pathways: list[dict[str, str | float]]


class SensitivityInterpretation(BaseModel):
    """Provisional, non-thresholded context relative to GDSC training distribution."""

    provisional_note: str
    percentile_in_gdsc: float
    z_score_vs_gdsc: float
    ic50_conversion_note: str
    threshold_warning: str


class PredictionResponse(BaseModel):
    """Full prediction + explanation response."""

    prediction_id: str
    drug_id: str
    cell_id: str
    predicted_neg_log10_ic50: float
    predicted_ic50_um: float
    model_mode: Literal["Loaded", "Demo"]
    model_name: str
    interpretation: SensitivityInterpretation
    explanation: ExplanationPayload
    inference_ms: float | None = None
    explanation_ms: float | None = None
    created_at: str


class PredictionRecordSummary(BaseModel):
    """Compact prediction history row."""

    prediction_id: str
    drug_id: str
    cell_id: str
    predicted_neg_log10_ic50: float
    predicted_ic50_um: float | None
    model_mode: Literal["Loaded", "Demo"]
    model_name: str
    created_at: str
