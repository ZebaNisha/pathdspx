"""Backend API, authentication, authorization, ML inference, and persistence tests."""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.main import create_app


def _make_settings(
    tmp_path: Path,
    model_mode: str = "auto",
    bad_ckpt: bool = False,
    rate_limit: int = 20,
) -> Settings:
    repo_root = BACKEND_ROOT.parent
    ckpt = (
        tmp_path / "missing.pt"
        if bad_ckpt
        else repo_root / "results_ex" / "models" / "C3_s2_11_f0.pt"
    )
    db_file = tmp_path / "test_predictions.db"
    return Settings(
        app_name="PathDSP-X Test API",
        app_version="2.0.0",
        environment="test",
        model_mode=model_mode,
        model_path=ckpt,
        drug_store_path=BACKEND_ROOT / "data" / "drug_store.parquet",
        cell_store_path=BACKEND_ROOT / "data" / "cell_store.parquet",
        metadata_path=BACKEND_ROOT / "data" / "metadata.json",
        database_url=f"sqlite:///{db_file.as_posix()}",
        database_path=db_file,
        cors_origins=("http://localhost:5173",),
        log_level="WARNING",
        jwt_secret_key="test-secret-key-for-pytest-only-32bytes",
        jwt_algorithm="HS256",
        access_token_expire_minutes=60,
        session_cookie_name="pathdspx_session",
        csrf_cookie_name="pathdspx_csrf",
        cookie_secure=False,
        cookie_samesite="lax",
        smtp_host=None,
        smtp_port=587,
        smtp_user=None,
        smtp_password=None,
        smtp_from=None,
        frontend_base_url="http://localhost:5173",
        rate_limit_auth_requests=rate_limit,
        rate_limit_auth_window_seconds=60,
    )


def _register_and_csrf(client: TestClient, email: str, name: str, password: str) -> str:
    r = client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": name, "password": password},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["authenticated"] is True
    assert data["user"]["email"] == email.lower()
    return str(data["csrf_token"])


def test_public_endpoints_and_unauthenticated_blocking(tmp_path: Path) -> None:
    """Health and metadata are public; all prediction and session routes require auth."""
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert client.get("/api/v1/metadata").status_code == 200
        assert client.get("/api/v1/drugs?q=OTX").json()["total"] >= 1
        assert client.get("/api/v1/cell-lines?q=SIDM00482").json()["total"] == 1

        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/predictions").status_code == 401
        assert (
            client.post(
                "/api/v1/predict",
                json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "real"},
            ).status_code
            == 401
        )


def test_authenticated_real_prediction_and_cross_user_isolation(tmp_path: Path) -> None:
    """Authenticated user gets real C3 prediction; another user cannot access it."""
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client_a, TestClient(app) as client_b:
        csrf_a = _register_and_csrf(client_a, "alice@lab.org", "Alice", "StrongPass123!")
        _register_and_csrf(client_b, "bob@lab.org", "Bob", "StrongPass456!")

        # Missing CSRF header should fail with 403
        r_no_csrf = client_a.post(
            "/api/v1/predict",
            json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "real"},
        )
        assert r_no_csrf.status_code == 403

        # Valid authenticated prediction
        r_pred = client_a.post(
            "/api/v1/predict",
            headers={"X-CSRF-Token": csrf_a},
            json={"drug_id": "AT13148", "cell_id": "SIDM00003", "mode": "real"},
        )
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["model_mode"] == "Loaded"
        assert pred["explanation"]["method"] == "shap.GradientExplainer"
        assert pred["explanation"]["top_pathways"]
        assert abs(pred["predicted_neg_log10_ic50"] - (-1.662305)) < 1e-4
        pid = pred["prediction_id"]

        # Owner can read history, detail, explanation, and delete
        assert len(client_a.get("/api/v1/predictions").json()) == 1
        assert client_a.get(f"/api/v1/predictions/{pid}").status_code == 200
        assert client_a.get(f"/api/v1/predictions/{pid}/explanation").status_code == 200

        # Cross-user access blocked (history, detail, explanation, delete)
        assert client_b.get("/api/v1/predictions").json() == []
        assert client_b.get(f"/api/v1/predictions/{pid}").status_code == 404
        assert client_b.get(f"/api/v1/predictions/{pid}/explanation").status_code == 404
        assert client_b.delete(f"/api/v1/predictions/{pid}").status_code in (403, 404)

        # Owner deletes prediction
        assert client_a.delete(f"/api/v1/predictions/{pid}", headers={"X-CSRF-Token": csrf_a}).status_code == 200
        assert client_a.get(f"/api/v1/predictions/{pid}").status_code == 404

        # Logout revokes session
        r_out = client_a.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf_a})
        assert r_out.status_code == 200
        assert client_a.get("/api/v1/auth/me").status_code == 401


def test_login_rate_limiting_and_forgot_password_honesty(tmp_path: Path) -> None:
    """Rate limiter blocks brute force; forgot-password discloses unconfigured SMTP."""
    with TestClient(create_app(_make_settings(tmp_path, rate_limit=3))) as client:
        for _ in range(3):
            r = client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@lab.org", "password": "wrong"},
            )
            assert r.status_code == 401

        r_limited = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@lab.org", "password": "wrong"},
        )
        assert r_limited.status_code == 429

        r_fp = client.post(
            "/api/v1/auth/forgot-password",
            json={"email": "nobody@lab.org"},
        )
        assert r_fp.status_code == 200
        assert r_fp.json()["email_delivery_configured"] is False


def test_real_mode_missing_model_and_validation(tmp_path: Path) -> None:
    """Real mode must not turn an implicit prediction into a demo."""
    with TestClient(create_app(_make_settings(tmp_path, "real", bad_ckpt=True))) as client:
        assert client.get("/health/ready").status_code == 503
        csrf = _register_and_csrf(client, "test@example.org", "Researcher", "Passphrase123")
        headers = {"X-CSRF-Token": csrf}
        pair = {"drug_id": "AT13148", "cell_id": "SIDM00003"}
        assert client.post("/api/v1/predict", json=pair, headers=headers).status_code == 503
        assert client.post("/api/v1/predict", json={**pair, "drug_id": " "}, headers=headers).status_code == 422
        response = client.options("/api/v1/predictions/id", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "DELETE",
        })
        assert response.status_code == 200


def test_session_and_password_reset(tmp_path: Path) -> None:
    """Reset is single-use and invalidates existing sessions; logout revokes the JWT."""
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/v1/auth/session").json()["authenticated"] is False
        _register_and_csrf(client, "qa@example.org", "Researcher", "OldPassword123")
        uid = client.get("/api/v1/auth/me").json()["user"]["id"]
        token = "test-single-use-token"
        app.state.service.repo.create_reset_token(uid, token)
        reset = {"token": token, "new_password": "NewPassword123"}
        assert client.post("/api/v1/auth/reset-password", json=reset).status_code == 200
        assert client.post("/api/v1/auth/reset-password", json=reset).status_code == 400
        assert client.get("/api/v1/auth/me").status_code == 401
        login = client.post("/api/v1/auth/login", json={"email": "qa@example.org", "password": reset["new_password"]})
        assert login.status_code == 200
        old_session = client.cookies.get("pathdspx_session")
        assert client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": login.json()["csrf_token"]}).status_code == 200
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {old_session}"}).status_code == 401


def test_model_loader_remote_sha256_verification(tmp_path: Path, monkeypatch) -> None:
    """ModelLoader must download HTTPS artifacts only when SHA-256 matches, never loading unverified files."""
    from app.ml.model_loader import ModelLoader

    real_ckpt = BACKEND_ROOT.parent / "results_ex" / "models" / "C3_s2_11_f0.pt"
    ckpt_bytes = real_ckpt.read_bytes()
    real_sha = hashlib.sha256(ckpt_bytes).hexdigest()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60, context=None: _FakeResp(ckpt_bytes))

    # Reject non-HTTPS URLs
    bad_scheme = ModelLoader(tmp_path / "bad_scheme.pt", model_url="http://example.com/model.pt", model_sha256=real_sha)
    assert bad_scheme.load() is None
    assert "https://" in (bad_scheme.load_error or "")

    # Reject missing SHA-256
    no_sha = ModelLoader(tmp_path / "no_sha.pt", model_url="https://example.com/model.pt", model_sha256=None)
    assert no_sha.load() is None
    assert "PATHDSP_MODEL_SHA256" in (no_sha.load_error or "")

    # Reject SHA-256 mismatch and keep target absent
    mismatch_target = tmp_path / "mismatch.pt"
    bad_hash = ModelLoader(mismatch_target, model_url="https://example.com/model.pt", model_sha256="0" * 64)
    assert bad_hash.load() is None
    assert "SHA-256 mismatch" in (bad_hash.load_error or "")
    assert not mismatch_target.exists()

    # Accept verified HTTPS download and load real C3 checkpoint
    ok_target = tmp_path / "nested" / "C3_s2_11_f0.pt"
    ok_loader = ModelLoader(ok_target, model_url="https://example.com/C3_s2_11_f0.pt", model_sha256=real_sha)
    loaded = ok_loader.load()
    assert loaded is not None
    assert loaded.config_name == "C3"
    assert ok_target.is_file()
