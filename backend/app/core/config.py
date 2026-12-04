"""Environment-based configuration for the PathDSP-X backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str
    app_version: str
    model_mode: str
    model_path: Path
    drug_store_path: Path
    cell_store_path: Path
    metadata_path: Path
    database_path: Path
    cors_origins: tuple[str, ...]
    log_level: str


def _parse_origins(raw: str) -> tuple[str, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(items) if items else ("http://localhost:5173", "http://127.0.0.1:5173")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache application settings from environment."""
    backend_root = Path(__file__).resolve().parents[2]
    repo_root = backend_root.parent

    default_model = repo_root / "results_ex" / "models" / "C3_s2_11_f0.pt"
    if not default_model.is_file():
        alt_model = repo_root / "models" / "C3_s2_11_f0.pt"
        if alt_model.is_file():
            default_model = alt_model

    return Settings(
        app_name=os.getenv("PATHDSP_APP_NAME", "PathDSP-X Research API"),
        app_version=os.getenv("PATHDSP_APP_VERSION", "1.0.0"),
        model_mode=os.getenv("PATHDSP_MODEL_MODE", "auto").lower(),
        model_path=Path(os.getenv("PATHDSP_MODEL_PATH", str(default_model))),
        drug_store_path=Path(
            os.getenv("PATHDSP_DRUG_STORE_PATH", str(backend_root / "data" / "drug_store.parquet"))
        ),
        cell_store_path=Path(
            os.getenv("PATHDSP_CELL_STORE_PATH", str(backend_root / "data" / "cell_store.parquet"))
        ),
        metadata_path=Path(
            os.getenv("PATHDSP_METADATA_PATH", str(backend_root / "data" / "metadata.json"))
        ),
        database_path=Path(
            os.getenv("PATHDSP_DATABASE_PATH", str(backend_root / "data" / "predictions.db"))
        ),
        cors_origins=_parse_origins(
            os.getenv(
                "PATHDSP_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            )
        ),
        log_level=os.getenv("PATHDSP_LOG_LEVEL", "INFO").upper(),
    )
