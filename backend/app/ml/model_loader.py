"""Checkpoint loader for trained PathDSP-X / PathDSP PyTorch models."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import ssl
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_REMOTE_CHECKPOINT_BYTES = 100 * 1024 * 1024  # 100 MB upper bound for model artifacts


class ModelLoader:
    """Loads and caches a trained PyTorch checkpoint, downloading verified artifacts if configured."""

    def __init__(
        self,
        model_path: Path,
        model_url: str | None = None,
        model_sha256: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_url = (model_url or "").strip() or None
        self.model_sha256 = (model_sha256 or "").strip().lower() or None
        self.loaded: LoadedCheckpoint | None = None
        self.load_error: str | None = None

    def _download_verified_checkpoint(self) -> None:
        """Download checkpoint over HTTPS and verify SHA-256 before writing atomically to disk."""
        assert self.model_url is not None
        parsed = urlparse(self.model_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("PATHDSP_MODEL_URL must use https:// with a valid host.")
        if not self.model_sha256 or not _SHA256_RE.match(self.model_sha256):
            raise ValueError(
                "PATHDSP_MODEL_SHA256 (64 lowercase/uppercase hex chars) is required when downloading PATHDSP_MODEL_URL."
            )

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import certifi

            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_ctx = ssl.create_default_context()

        req = urllib.request.Request(
            self.model_url,
            headers={"User-Agent": "PathDSP-X-ModelLoader/1.0"},
        )
        hasher = hashlib.sha256()
        total_bytes = 0
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.model_path.name}.",
            suffix=".tmp",
            dir=str(self.model_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle, urllib.request.urlopen(
                req, timeout=60, context=ssl_ctx
            ) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_REMOTE_CHECKPOINT_BYTES:
                        raise ValueError(
                            f"Remote checkpoint exceeds {_MAX_REMOTE_CHECKPOINT_BYTES} byte limit."
                        )
                    hasher.update(chunk)
                    handle.write(chunk)
            digest = hasher.hexdigest()
            if digest != self.model_sha256:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch: expected {self.model_sha256}, got {digest}."
                )
            os.replace(tmp_path, self.model_path)
            logger.info(
                "Downloaded verified checkpoint to %s (%d bytes, sha256=%s)",
                self.model_path,
                total_bytes,
                digest,
            )
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def load(self) -> LoadedCheckpoint | None:
        """Load PyTorch checkpoint and scaler stats safely."""
        if not self.model_path.is_file():
            if self.model_url:
                try:
                    self._download_verified_checkpoint()
                except Exception as exc:
                    self.loaded = None
                    self.load_error = f"Failed to download model checkpoint: {exc}"
                    logger.exception(self.load_error)
                    return None
            else:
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
