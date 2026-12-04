"""Strictly isolated Demo Prediction service (clearly labelled DEMO, never masked as real ML)."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from uuid import uuid4

from app.core.errors import FeatureValidationError
from app.ml.predictor import build_interpretation
from app.schemas.prediction import (
    BlockContribution,
    ExplanationPayload,
    FeatureContribution,
    PathwayContribution,
    PredictionResponse,
)


class DemoPredictor:
    """Deterministic fallback demonstration predictor when real model mode is disabled/selected."""

    def predict(
        self,
        drug_id: str,
        cell_id: str,
        supported_drugs: list[str],
        supported_cells: list[str],
        ref_stats: dict[str, float],
    ) -> PredictionResponse:
        if supported_drugs and drug_id not in supported_drugs:
            raise FeatureValidationError(f"Unknown drug_id '{drug_id}' in metadata.")
        if supported_cells and cell_id not in supported_cells:
            raise FeatureValidationError(f"Unknown cell_id '{cell_id}' in metadata.")

        digest = hashlib.sha256(f"{drug_id}::{cell_id}".encode("utf-8")).digest()
        unit = int.from_bytes(digest[:4], "big") / float(2**32 - 1)
        demo_y = round(-3.0 + unit * 5.0, 6)
        ic50_um = round(10.0 ** (-demo_y), 6)

        demo_blocks = [
            BlockContribution(block="dg", label="DG-Net (Demo)", mean_abs_attribution=0.14, signed_attribution=0.22, share_pct=34.0, n_features=196),
            BlockContribution(block="exp", label="EXP (Demo)", mean_abs_attribution=0.11, signed_attribution=0.18, share_pct=28.0, n_features=187),
            BlockContribution(block="desc", label="RDKit Desc (Demo)", mean_abs_attribution=0.08, signed_attribution=0.11, share_pct=20.0, n_features=176),
            BlockContribution(block="mut", label="MUT-Net (Demo)", mean_abs_attribution=0.04, signed_attribution=-0.06, share_pct=10.0, n_features=196),
            BlockContribution(block="cnv", label="CNV-Net (Demo)", mean_abs_attribution=0.03, signed_attribution=0.04, share_pct=8.0, n_features=196),
        ]
        demo_pathways = [
            PathwayContribution(pathway="DEMO_ALK1_PATHWAY", block="DG", enrichment_score=1.42, attribution=0.18, abs_attribution=0.18, direction="increases_sensitivity"),
            PathwayContribution(pathway="DEMO_HDAC_CLASSIII_PATHWAY", block="DG", enrichment_score=1.15, attribution=0.13, abs_attribution=0.13, direction="increases_sensitivity"),
            PathwayContribution(pathway="DEMO_ARF3_PATHWAY", block="EXP", enrichment_score=-0.78, attribution=-0.09, abs_attribution=0.09, direction="decreases_sensitivity"),
        ]
        demo_features = [
            FeatureContribution(feature="DEMO_TARGETnNEIGHBOR_ALK1_PATHWAY", block="DG", raw_value=1.42, scaled_value=1.2, attribution=0.18, abs_attribution=0.18, direction="increases_sensitivity"),
            FeatureContribution(feature="DEMO_EXP_ARF3_PATHWAY", block="EXP", raw_value=-0.78, scaled_value=-0.7, attribution=-0.09, abs_attribution=0.09, direction="decreases_sensitivity"),
        ]

        return PredictionResponse(
            prediction_id=str(uuid4()),
            drug_id=drug_id,
            cell_id=cell_id,
            predicted_neg_log10_ic50=demo_y,
            predicted_ic50_um=ic50_um,
            model_mode="Demo",
            model_name="DEMO_PLACEHOLDER_NOT_SCIENTIFIC",
            interpretation=build_interpretation(demo_y, ref_stats),
            explanation=ExplanationPayload(
                is_demo=True,
                method="demonstration_placeholder (NOT real SHAP or PyTorch output)",
                caveat="DEMONSTRATION MODE ONLY: placeholder numbers, not a trained ML prediction.",
                block_contributions=demo_blocks,
                top_pathways=demo_pathways,
                top_features=demo_features,
                global_top_pathways=[],
            ),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
