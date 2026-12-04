"""Real trained PyTorch model prediction service."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import torch

from app.core.errors import ModelUnavailableError
from app.ml.explainer import ModelExplainer
from app.ml.feature_processor import FeatureProcessor
from app.ml.model_loader import LoadedCheckpoint
from app.schemas.prediction import PredictionResponse, SensitivityInterpretation


def build_interpretation(neg_log10_ic50: float, ref_stats: dict[str, float]) -> SensitivityInterpretation:
    """Build provisional, non-thresholded context relative to GDSC training distribution."""
    mean = float(ref_stats.get("mean", -1.062))
    std = float(ref_stats.get("std", 1.204)) or 1.0
    z = (neg_log10_ic50 - mean) / std
    # Approximate Gaussian percentile solely as distributional context
    pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    if z >= 0.5:
        rel_desc = "above the GDSC dataset mean (higher predicted sensitivity than average)"
    elif z <= -0.5:
        rel_desc = "below the GDSC dataset mean (lower predicted sensitivity than average)"
    else:
        rel_desc = "near the GDSC dataset mean"

    return SensitivityInterpretation(
        provisional_note=(
            f"Provisional distributional context: predicted -log10(IC50) = {neg_log10_ic50:.4f} "
            f"(z = {z:+.2f} relative to GDSC mean {mean:.3f}), which is {rel_desc}."
        ),
        percentile_in_gdsc=round(pct, 1),
        z_score_vs_gdsc=round(z, 3),
        ic50_conversion_note=(
            "Under the Tang & Gottlieb (2021) GDSC convention y = -log10(IC50 in µM), "
            "IC50 (µM) = 10^(-y). Higher -log10(IC50) corresponds to lower IC50."
        ),
        threshold_warning=(
            "No universal threshold classifies a cell line as 'sensitive' or 'resistant' "
            "(drug- and lineage-dependent per Tang & Gottlieb, 2021)."
        ),
    )


class RealPredictor:
    """Executes inference and local attribution with a loaded PyTorch checkpoint."""

    def __init__(
        self,
        checkpoint: LoadedCheckpoint | None,
        feature_processor: FeatureProcessor,
        explainer: ModelExplainer,
    ) -> None:
        self.checkpoint = checkpoint
        self.feature_processor = feature_processor
        self.explainer = explainer

    def predict(
        self,
        drug_id: str,
        cell_id: str,
        custom_features: dict[str, float] | None = None,
        global_pathways: list[dict[str, str | float]] | None = None,
    ) -> PredictionResponse:
        if self.checkpoint is None:
            raise ModelUnavailableError("No trained PyTorch checkpoint is loaded.")

        assembled = self.feature_processor.prepare(
            drug_id=drug_id,
            cell_id=cell_id,
            config_name=self.checkpoint.config_name,
            scaler_mean=self.checkpoint.scaler_mean,
            scaler_std=self.checkpoint.scaler_std,
            scaler_std_eps=self.checkpoint.scaler_std_eps,
            scaler_clip=self.checkpoint.scaler_clip,
            custom_features=custom_features,
        )

        with torch.no_grad():
            pred_val = float(
                self.checkpoint.model(torch.from_numpy(assembled.scaled_vector)).item()
            )
        ic50_um = float(10.0 ** (-pred_val))

        ref_stats = self.feature_processor.metadata.get(
            "response_reference_stats",
            {
                "mean": self.feature_processor.metadata.get("resp_mean", -1.062),
                "std": self.feature_processor.metadata.get("resp_std", 1.204),
            },
        )
        interp = build_interpretation(pred_val, ref_stats)

        explanation = self.explainer.explain(
            model=self.checkpoint.model,
            raw_vector=assembled.raw_vector,
            scaled_vector=assembled.scaled_vector,
            feature_names=assembled.feature_names,
            block_labels=assembled.block_labels,
            global_pathways=global_pathways or [],
        )

        return PredictionResponse(
            prediction_id=str(uuid4()),
            drug_id=drug_id,
            cell_id=cell_id,
            predicted_neg_log10_ic50=round(pred_val, 6),
            predicted_ic50_um=round(ic50_um, 6),
            model_mode="Loaded",
            model_name=(
                f"{self.checkpoint.config_name}_{self.checkpoint.protocol}_"
                f"s{self.checkpoint.seed}_f{self.checkpoint.fold}"
            ),
            interpretation=interp,
            explanation=explanation,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
