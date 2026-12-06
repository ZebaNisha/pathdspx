"""Checkpoint loader for trained PathDSP-X / PathDSP PyTorch models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.ml.architectures import BaselineFNN, PathDSPX

logger = logging.getLogger("pathdsp.model_loader")


@dataclass
class LoadedCheckpoint:
    """Loaded PyTorch model together with exact fold scaler statistics."""

    config_name: str
    protocol: str
    fold: int
    seed: int
    dims: dict[str, int]
    model: torch.nn.Module
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    scaler_std_eps: float
    scaler_clip: float | None
    checkpoint_path: Path


class ModelLoader:
    """Loads and caches a trained PyTorch checkpoint if available on disk."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.loaded: LoadedCheckpoint | None = None
        self.load_error: str | None = None

    def load(self) -> LoadedCheckpoint | None:
        """Load PyTorch checkpoint and scaler stats safely."""
        if not self.model_path.is_file():
            self.load_error = f"Checkpoint file not found at {self.model_path}"
            logger.warning(self.load_error)
            return None

        try:
            ckpt: dict[str, Any] = torch.load(
                self.model_path, map_location=torch.device("cpu"), weights_only=False
            )
            cfg_name = str(ckpt["config_name"])
            dims = {str(k): int(v) for k, v in ckpt["dims"].items()}
            model_cfg = dict(ckpt["model_cfg"])

            if cfg_name in ("C0", "C1", "C1a", "C1b"):
                model: torch.nn.Module = BaselineFNN(
                    in_dim=sum(dims.values()),
                    hidden=[int(h) for h in model_cfg["hidden"]],
                    dropout=float(model_cfg["dropout"]),
                )
            elif cfg_name in ("C2", "C3"):
                model = PathDSPX(dims=dims, cfg=model_cfg)
            else:
                raise ValueError(f"Unsupported checkpoint config: {cfg_name!r}")

            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            for key in ("scaler_mean", "scaler_std"):
                values = np.asarray(ckpt[key])
                if values.shape != (sum(dims.values()),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid checkpoint {key}")

            self.loaded = LoadedCheckpoint(
                config_name=cfg_name,
                protocol=str(ckpt["protocol"]),
                fold=int(ckpt["fold"]),
                seed=int(ckpt["seed"]),
                dims=dims,
                model=model,
                scaler_mean=np.asarray(ckpt["scaler_mean"], dtype=np.float64),
                scaler_std=np.asarray(ckpt["scaler_std"], dtype=np.float64),
                scaler_std_eps=float(ckpt["scaler_std_eps"]),
                scaler_clip=None if ckpt["scaler_clip"] is None else float(ckpt["scaler_clip"]),
                checkpoint_path=self.model_path,
            )
            self.load_error = None
            logger.info(
                "Loaded trained checkpoint %s (%s %s f%d s%d, total_dim=%d)",
                self.model_path.name,
                cfg_name,
                self.loaded.protocol,
                self.loaded.fold,
                self.loaded.seed,
                sum(dims.values()),
            )
            return self.loaded
        except Exception as exc:
            self.loaded = None
            self.load_error = f"Failed to load model checkpoint: {exc}"
            logger.exception(self.load_error)
            return None
