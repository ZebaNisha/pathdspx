"""Application service coordinating model loading, predictions, explanations, and DB storage."""

from __future__ import annotations

import logging
from threading import BoundedSemaphore
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.errors import ModelUnavailableError, PredictionNotFoundError
from app.database.db import DatabaseManager
from app.ml.demo_predictor import DemoPredictor
from app.ml.explainer import ModelExplainer, strip_pathway_prefix
from app.ml.feature_processor import FeatureProcessor
from app.ml.model_loader import LoadedCheckpoint, ModelLoader
from app.ml.predictor import RealPredictor
from app.schemas.prediction import (
    FeatureBlockInfo,
    HealthResponse,
    MetadataResponse,
    PredictRequest,
    PredictionRecordSummary,
    PredictionResponse,
)

logger = logging.getLogger("pathdsp.service")


class PredictionService:
    """Facade connecting FastAPI routes to ML services and SQLite storage."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.inference_slot = BoundedSemaphore(1)
        self.repo = DatabaseManager(settings.database_url, settings.database_path)
        self.feature_processor = FeatureProcessor(
            drug_store_path=settings.drug_store_path,
            cell_store_path=settings.cell_store_path,
            metadata_path=settings.metadata_path,
        )
        self.model_loader = ModelLoader(
            settings.model_path,
            model_url=settings.model_url,
            model_sha256=settings.model_sha256,
        )
        self.explainer = ModelExplainer(ig_steps=50)
        self.demo_predictor = DemoPredictor()
        self.checkpoint: LoadedCheckpoint | None = None
        self.real_predictor: RealPredictor | None = None
        self.global_pathways: list[dict[str, str | float]] = []

    def startup(self) -> None:
        """Initialize database, feature store, and optional PyTorch checkpoint."""
        self.repo.init_db()
        self.feature_processor.load()

        if self.settings.model_mode != "demo":
            self.checkpoint = self.model_loader.load()
            if self.checkpoint is not None:
                if self.feature_processor.loaded:
                    _, labels = self.feature_processor._ordered_columns(self.checkpoint.config_name)
                    dims = {key: labels.count(key) for key in ("dg", "exp", "mut", "cnv")}
                    dims["drug"] = sum(labels.count(key) for key in ("chem", "maccs", "desc"))
                    if dims != self.checkpoint.dims:
                        raise ValueError("Feature-store block dimensions differ from checkpoint.")
                self.real_predictor = RealPredictor(
                    checkpoint=self.checkpoint,
                    feature_processor=self.feature_processor,
                    explainer=self.explainer,
                )
                self.global_pathways = self._compute_weight_norm_global_pathways()
            elif self.settings.model_mode == "real":
                logger.error("PATHDSP_MODEL_MODE=real requested, but model checkpoint failed to load.")

    def _compute_weight_norm_global_pathways(self) -> list[dict[str, str | float]]:
        """Extract exact first-layer weight L2 norms per pathway column from loaded checkpoint."""
        if self.checkpoint is None or not self.feature_processor.metadata:
            return []
        cols_meta = self.feature_processor.metadata.get("columns", {})
        model = self.checkpoint.model
        entries: list[dict[str, str | float]] = []

        if self.checkpoint.config_name in ("C2", "C3"):
            for bl in ("dg", "exp", "mut", "cnv"):
                w = model.encoders[bl][0].weight.detach().cpu().numpy()
                col_norms = np.linalg.norm(w, axis=0)
                for col, norm_val in zip(cols_meta.get(bl, []), col_norms):
                    entries.append(
                        {
                            "pathway": strip_pathway_prefix(col, bl),
                            "block": bl.upper(),
                            "weight_l2_norm": round(float(norm_val), 5),
                        }
                    )
        entries.sort(key=lambda x: float(x["weight_l2_norm"]), reverse=True)
        return entries[:15]

    @property
    def is_real_ready(self) -> bool:
        return (
            self.settings.model_mode != "demo"
            and self.checkpoint is not None
            and self.feature_processor.loaded
            and self.real_predictor is not None
        )

    def get_health(self) -> HealthResponse:
        status = "Demo"
        model_name = "DEMO_MODE"
        attribution = "demonstration_placeholder"
        if self.is_real_ready and self.checkpoint is not None:
            status = "Loaded"
            checkpoint = self.checkpoint
            model_name = f"{checkpoint.config_name}_{checkpoint.protocol}_s{checkpoint.seed}_f{checkpoint.fold}"
            attribution = self.explainer.backend_name
        elif self.settings.model_mode == "real":
            status = model_name = attribution = "Unavailable"
        return HealthResponse(
            status="ok",
            model_loaded=self.is_real_ready,
            model_status=status,
            model_name=model_name,
            feature_store_loaded=self.feature_processor.loaded,
            attribution_backend=attribution,
        )

    def get_metadata(self) -> MetadataResponse:
        meta = self.feature_processor.metadata
        fb = meta.get("feature_blocks", {})
        block_infos = [
            FeatureBlockInfo(
                name="CHEM",
                label="Chemical Structure (Morgan + Keys/Desc)",
                count=(self.checkpoint.dims["drug"] if self.checkpoint else
                       int(fb.get("chem", 256)) + int(fb.get("maccs", 0)) + int(fb.get("desc", 0))),
                entity="drug",
                description="Morgan fingerprints augmented with retained MACCS structural keys and RDKit 2D descriptors in C3.",
            ),
            FeatureBlockInfo(
                name="DG-Net",
                label="Drug-Gene Target Pathways",
                count=int(fb.get("dg", 196)),
                entity="drug",
                description="NetPEA pathway enrichment across drug targets and STRING PPI neighbors (constant within a drug).",
            ),
            FeatureBlockInfo(
                name="EXP",
                label="Gene Expression Pathways",
                count=int(fb.get("exp", 187)),
                entity="cell",
                description="ssGSEA normalized enrichment scores over cell-line transcriptomics.",
            ),
            FeatureBlockInfo(
                name="MUT-Net",
                label="Somatic Mutation Pathways",
                count=int(fb.get("mut", 196)),
                entity="cell",
                description="Co-expression-weighted NetPEA pathway enrichment of somatic mutations.",
            ),
            FeatureBlockInfo(
                name="CNV-Net",
                label="Copy Number Variation Pathways",
                count=int(fb.get("cnv", 196)),
                entity="cell",
                description="NetPEA pathway enrichment of non-neutral GISTIC copy-number alterations.",
            ),
        ]
        total_features = sum(b.count for b in block_infos)
        health = self.get_health()
        return MetadataResponse(
            project_name="PathDSP",
            model_status=health.model_status,
            model_name=(
                f"{self.checkpoint.config_name} (PathDSP-X)"
                if self.is_real_ready and self.checkpoint is not None
                else health.model_name
            ),
            checkpoint_config=self.checkpoint.config_name if self.checkpoint is not None else None,
            supported_drugs=list(meta.get("drugs", [])),
            supported_cells=list(meta.get("cells", [])),
            total_drugs=int(meta.get("n_drugs", 0)),
            total_cells=int(meta.get("n_cells", 0)),
            num_cancer_pathways=int(fb.get("dg", 196)),
            total_features=total_features,
            feature_blocks=block_infos,
            response_scale="-log10(IC50 in uM)",
            response_reference_stats={
                "mean": float(meta.get("resp_mean", -1.062)),
                "std": float(meta.get("resp_std", 1.204)),
                "min": float(meta.get("resp_min", -4.074)),
                "max": float(meta.get("resp_max", 3.739)),
            },
        )

    def predict(self, req: PredictRequest, user_id: str) -> PredictionResponse:
        """Route prediction to real PyTorch model or explicit demo fallback, and persist to DB."""
        drug_id = req.drug_id.strip()
        cell_id = req.cell_id.strip()

        use_real: bool
        if req.mode == "demo":
            if self.settings.environment == "production":
                raise ModelUnavailableError("Demo predictions are disabled in production.")
            use_real = False
        elif req.mode == "real" or self.settings.model_mode == "real":
            if not self.is_real_ready:
                raise ModelUnavailableError(
                    "Real PyTorch model checkpoint or feature stores are not loaded."
                )
            use_real = True
        else:  # auto
            use_real = self.is_real_ready

        if use_real and self.real_predictor is not None:
            if not self.inference_slot.acquire(timeout=2):
                raise ModelUnavailableError("Inference is busy. Retry shortly.")
            try:
                result = self.real_predictor.predict(
                    drug_id=drug_id,
                    cell_id=cell_id,
                    custom_features=req.custom_features,
                    global_pathways=self.global_pathways,
                )
            finally:
                self.inference_slot.release()
        else:
            meta = self.feature_processor.metadata
            ref_stats = {
                "mean": float(meta.get("resp_mean", -1.062)),
                "std": float(meta.get("resp_std", 1.204)),
            }
            result = self.demo_predictor.predict(
                drug_id=drug_id,
                cell_id=cell_id,
                supported_drugs=list(meta.get("drugs", [])),
                supported_cells=list(meta.get("cells", [])),
                ref_stats=ref_stats,
            )

        self.repo.save_prediction(user_id=user_id, record=result.model_dump())
        return result

    def get_prediction(self, prediction_id: str, user_id: str) -> PredictionResponse:
        data = self.repo.get_prediction_for_user(prediction_id, user_id=user_id)
        if data is None:
            raise PredictionNotFoundError(prediction_id)
        return PredictionResponse.model_validate(data)

    def get_explanation(self, prediction_id: str, user_id: str) -> Any:
        from app.schemas.prediction import ExplanationPayload

        data = self.repo.get_explanation_for_user(prediction_id, user_id=user_id)
        if data is None:
            raise PredictionNotFoundError(prediction_id)
        return ExplanationPayload.model_validate(data)

    def delete_prediction(self, prediction_id: str, user_id: str) -> None:
        deleted = self.repo.delete_prediction_for_user(prediction_id, user_id=user_id)
        if not deleted:
            raise PredictionNotFoundError(prediction_id)
        self.repo.record_audit_event("prediction_deleted", user_id=user_id, metadata={"prediction_id": prediction_id})

    def list_predictions(self, user_id: str, limit: int = 25) -> list[PredictionRecordSummary]:
        rows = self.repo.list_predictions_for_user(user_id=user_id, limit=limit)
        return [PredictionRecordSummary.model_validate(row) for row in rows]
