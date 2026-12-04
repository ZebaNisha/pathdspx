"""Backend API, ML inference, validation, and SQLite persistence tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.main import create_app


def _make_settings(tmp_path: Path, model_mode: str = "auto", bad_ckpt: bool = False) -> Settings:
    repo_root = BACKEND_ROOT.parent
    ckpt = (
        tmp_path / "missing.pt"
        if bad_ckpt
        else repo_root / "results_ex" / "models" / "C3_s2_11_f0.pt"
    )
    return Settings(
        app_name="PathDSP-X Test API",
        app_version="1.0.0",
        model_mode=model_mode,
        model_path=ckpt,
        drug_store_path=BACKEND_ROOT / "data" / "drug_store.parquet",
        cell_store_path=BACKEND_ROOT / "data" / "cell_store.parquet",
        metadata_path=BACKEND_ROOT / "data" / "metadata.json",
        database_path=tmp_path / "test_predictions.db",
        cors_origins=("http://localhost:5173",),
        log_level="WARNING",
    )


def test_health_and_metadata_loaded(tmp_path: Path) -> None:
    """Health and metadata reflect the real loaded checkpoint and feature store."""
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_loaded"] is True
        assert h["model_status"] == "Loaded"
        assert h["feature_store_loaded"] is True

        r_meta = client.get("/api/v1/metadata")
        assert r_meta.status_code == 200
        m = r_meta.json()
        assert m["total_drugs"] == 144
        assert m["total_cells"] == 319
        assert m["num_cancer_pathways"] == 196
        assert len(m["feature_blocks"]) == 5


def test_real_prediction_and_history_roundtrip(tmp_path: Path) -> None:
    """Real C3 inference predicts exact -log10(IC50), computes IC50 & attributions, and persists to SQLite."""
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        resp = client.post(
            "/api/v1/predict",
            json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "real"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_mode"] == "Loaded"
        assert data["explanation"]["is_demo"] is False
        assert abs(data["predicted_neg_log10_ic50"] - (-1.662305)) < 1e-4
        expected_ic50 = 10.0 ** (-data["predicted_neg_log10_ic50"])
        assert abs(data["predicted_ic50_um"] - expected_ic50) < 1e-3
        assert len(data["explanation"]["block_contributions"]) >= 5
        assert len(data["explanation"]["top_pathways"]) == 20
        assert len(data["explanation"]["top_features"]) == 15

        pid = data["prediction_id"]
        r_get = client.get(f"/api/v1/predictions/{pid}")
        assert r_get.status_code == 200
        assert r_get.json()["drug_id"] == "AT13148"

        r_list = client.get("/api/v1/predictions")
        assert r_list.status_code == 200
        assert len(r_list.json()) == 1
        assert r_list.json()[0]["prediction_id"] == pid


def test_demo_mode_and_validation_errors(tmp_path: Path) -> None:
    """Demo mode stays cleanly isolated; invalid drug/cell or missing ID returns proper HTTP errors."""
    with TestClient(create_app(_make_settings(tmp_path, model_mode="demo", bad_ckpt=True))) as client:
        h = client.get("/health").json()
        assert h["model_loaded"] is False
        assert h["model_status"] == "Demo"

        r_demo = client.post(
            "/api/v1/predict",
            json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "demo"},
        )
        assert r_demo.status_code == 200
        assert r_demo.json()["model_mode"] == "Demo"
        assert r_demo.json()["explanation"]["is_demo"] is True

        r_force_real = client.post(
            "/api/v1/predict",
            json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "real"},
        )
        assert r_force_real.status_code == 503

        r_bad_drug = client.post(
            "/api/v1/predict",
            json={"drug_id": "NON_EXISTENT_DRUG_XYZ", "cell_id": "SIDM00003", "mode": "demo"},
        )
        assert r_bad_drug.status_code == 422

        r_missing_id = client.get("/api/v1/predictions/does-not-exist")
        assert r_missing_id.status_code == 404


def test_real_mode_rejects_unknown_drug_without_complete_custom_features(tmp_path: Path) -> None:
    """Real predictor fails with 422 when drug/features are unavailable rather than faking a prediction."""
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        r_err = client.post(
            "/api/v1/predict",
            json={"drug_id": "UNSEEN_DRUG", "cell_id": "SIDM00003", "mode": "real"},
        )
        assert r_err.status_code == 422
        assert r_err.json()["code"] == "FEATURE_VALIDATION_ERROR"
