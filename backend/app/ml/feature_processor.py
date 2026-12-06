"""Feature retrieval, validation, ordering, and normalization layer."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import FeatureValidationError

logger = logging.getLogger("pathdsp.feature_processor")


@dataclass
class AssembledFeatures:
    """Validated and scaled feature payload aligned to the trained model."""

    raw_vector: np.ndarray
    scaled_vector: np.ndarray
    feature_names: list[str]
    block_labels: list[str]


class FeatureProcessor:
    """Retrieves, validates, orders, and normalizes drug + cell modality blocks."""

    def __init__(
        self,
        drug_store_path: Path,
        cell_store_path: Path,
        metadata_path: Path,
    ) -> None:
        self.drug_store_path = Path(drug_store_path)
        self.cell_store_path = Path(cell_store_path)
        self.metadata_path = Path(metadata_path)
        self.drug_df: pd.DataFrame | None = None
        self.cell_df: pd.DataFrame | None = None
        self.metadata: dict[str, Any] = {}
        self.loaded = False

    def load(self) -> None:
        """Load drug/cell parquet stores and metadata JSON into memory."""
        if not self.metadata_path.is_file():
            logger.warning("Metadata file not found at %s", self.metadata_path)
            return
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        if self.drug_store_path.is_file() and self.cell_store_path.is_file():
            self.drug_df = pd.read_parquet(self.drug_store_path)
            self.drug_df.index = self.drug_df.index.astype(str)
            self.cell_df = pd.read_parquet(self.cell_store_path)
            self.cell_df.index = self.cell_df.index.astype(str)
            columns = self.metadata["columns"]
            for frame, keys, catalog in (
                (self.drug_df, ("chem", "maccs", "desc", "dg"), "drugs"),
                (self.cell_df, ("exp", "mut", "cnv"), "cells"),
            ):
                expected = [name for key in keys for name in columns[key]]
                if (not frame.index.is_unique or set(frame.index) != set(self.metadata[catalog])
                        or not frame.columns.is_unique or set(frame.columns) != set(expected)
                        or not np.isfinite(frame.to_numpy()).all()):
                    raise ValueError(f"Feature store does not match {catalog} metadata or contains non-finite values.")
            self.loaded = True
            logger.info(
                "Loaded feature stores: %d drugs x %d cols, %d cells x %d cols",
                len(self.drug_df),
                self.drug_df.shape[1],
                len(self.cell_df),
                self.cell_df.shape[1],
            )
        else:
            self.loaded = False
            logger.warning("Drug/cell feature store parquets missing; real feature lookup unavailable.")

    def _ordered_columns(self, config_name: str) -> tuple[list[str], list[str]]:
        cols_meta = self.metadata.get("columns", {})
        chem_cols = list(cols_meta.get("chem", []))
        maccs_cols = list(cols_meta.get("maccs", []))
        desc_cols = list(cols_meta.get("desc", []))
        dg_cols = list(cols_meta.get("dg", []))
        exp_cols = list(cols_meta.get("exp", []))
        mut_cols = list(cols_meta.get("mut", []))
        cnv_cols = list(cols_meta.get("cnv", []))

        names: list[str] = []
        blocks: list[str] = []

        for col in chem_cols:
            names.append(col)
            blocks.append("chem")
        if config_name in ("C1", "C1a", "C3"):
            for col in maccs_cols:
                names.append(col)
                blocks.append("maccs")
        if config_name in ("C1", "C1b", "C3"):
            for col in desc_cols:
                names.append(col)
                blocks.append("desc")
        for b_name, col_list in (
            ("dg", dg_cols),
            ("exp", exp_cols),
            ("mut", mut_cols),
            ("cnv", cnv_cols),
        ):
            for col in col_list:
                names.append(col)
                blocks.append(b_name)
        return names, blocks

    def prepare(
        self,
        drug_id: str,
        cell_id: str,
        config_name: str,
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
        scaler_std_eps: float,
        scaler_clip: float | None,
        custom_features: dict[str, float] | None = None,
    ) -> AssembledFeatures:
        """Assemble and normalize exact feature vector for (drug_id, cell_id)."""
        if not self.loaded or self.drug_df is None or self.cell_df is None:
            raise FeatureValidationError(
                "Molecular and omics feature stores are not loaded on the backend.",
                status_code=503,
            )

        feat_names, block_labels = self._ordered_columns(config_name)
        if not feat_names:
            raise FeatureValidationError("Feature metadata is empty or corrupted.", status_code=500)

        if len(feat_names) != int(scaler_mean.shape[0]):
            raise FeatureValidationError(
                f"Feature dimension mismatch: assembled {len(feat_names)} vs checkpoint {scaler_mean.shape[0]}."
            )

        if drug_id not in self.drug_df.index:
            if custom_features is None:
                raise FeatureValidationError(
                    f"Drug '{drug_id}' is not in the molecular feature store, and no custom molecular features were provided."
                )
            drug_series = pd.Series(dtype=np.float64)
        else:
            drug_series = self.drug_df.loc[drug_id]

        if cell_id not in self.cell_df.index:
            if custom_features is None:
                raise FeatureValidationError(
                    f"Cancer cell line '{cell_id}' is not in the omics feature store, and no custom omics features were provided."
                )
            cell_series = pd.Series(dtype=np.float64)
        else:
            cell_series = self.cell_df.loc[cell_id]

        raw_vals = np.empty(len(feat_names), dtype=np.float64)
        missing_cols: list[str] = []
        overrides = custom_features or {}
        if overrides.keys() - set(feat_names):
            raise FeatureValidationError("Custom features contain unknown column names.")

        for i, col in enumerate(feat_names):
            if col in overrides:
                val = float(overrides[col])
            elif col in drug_series.index:
                val = float(drug_series[col])
            elif col in cell_series.index:
                val = float(cell_series[col])
            else:
                missing_cols.append(col)
                continue
            if not np.isfinite(val):
                raise FeatureValidationError(f"Feature '{col}' contains non-finite value (NaN or Inf).")
            raw_vals[i] = val

        if missing_cols:
            raise FeatureValidationError(
                f"Missing {len(missing_cols)} required features (first 5: {missing_cols[:5]}). "
                "Complete CHEM, DG-Net, EXP, MUT-Net, and CNV-Net features are required."
            )

        low_std = scaler_std < float(scaler_std_eps)
        safe_std = np.where(low_std, 1.0, scaler_std)
        scaled = (raw_vals - scaler_mean) / safe_std
        if np.any(low_std):
            scaled[low_std] = 0.0
        if scaler_clip is not None:
            scaled = np.clip(scaled, -float(scaler_clip), float(scaler_clip))
        scaled_f32 = scaled.astype(np.float32).reshape(1, -1)

        return AssembledFeatures(
            raw_vector=raw_vals,
            scaled_vector=scaled_f32,
            feature_names=feat_names,
            block_labels=block_labels,
        )
