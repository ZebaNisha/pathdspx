"""Modular database repository for users, reset tokens, and user-owned predictions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class DatabaseManager:
    """Database manager supporting SQLite locally and PostgreSQL via DATABASE_URL."""

    def __init__(self, database_url: str, fallback_sqlite_path: Path) -> None:
        self.database_url = database_url
        if database_url.startswith("sqlite:///"):
            self.backend = "sqlite"
            self.db_path = Path(database_url.replace("sqlite:///", "", 1))
        elif database_url.startswith(("postgresql://", "postgres://")):
            self.backend = "postgres"
            self.db_path = fallback_sqlite_path
        else:
            raise ValueError("DATABASE_URL must use sqlite:/// or postgresql://.")

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.backend == "postgres":
            try:
                import psycopg  # type: ignore
                from psycopg.rows import dict_row  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL DATABASE_URL configured, but 'psycopg' is not installed. "
                    "Install psycopg[binary] in production."
                ) from exc
            conn = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5)
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _ph(self, count: int) -> str:
        token = "%s" if self.backend == "postgres" else "?"
        return ", ".join([token] * count)

    def _p(self) -> str:
        return "%s" if self.backend == "postgres" else "?"

    def init_db(self) -> None:
        """Apply SQL migration and ensure backward-compatible columns exist."""
        migration_path = Path(__file__).resolve().parent / "migrations" / "001_initial.sql"
        sql_script = migration_path.read_text(encoding="utf-8")

        with self._connect() as conn:
            if self.backend == "sqlite":
                pred_cols = [
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(predictions)").fetchall()
                ]
                if pred_cols and "user_id" not in pred_cols:
                    conn.execute("ALTER TABLE predictions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
                user_cols = [
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(users)").fetchall()
                ]
                if user_cols:
                    if "status" not in user_cols:
                        conn.execute("ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
                    if "email_verified" not in user_cols:
                        conn.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0")
                    if "updated_at" not in user_cols:
                        conn.execute("ALTER TABLE users ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
                conn.executescript(sql_script)
            else:
                with conn.cursor() as cur:
                    for stmt in [s.strip() for s in sql_script.split(";") if s.strip()]:
                        cur.execute(stmt)

    def ping(self) -> bool:
        """Verify database connectivity for readiness checks."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    # --- Users ---
    def create_user(self, email: str, full_name: str, password_hash: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        user = {
            "id": str(uuid4()),
            "email": email.strip().lower(),
            "full_name": full_name.strip(),
            "password_hash": password_hash,
            "status": "active",
            "email_verified": 0,
            "created_at": now,
            "updated_at": now,
        }
        p = self._p()
        with self._connect() as conn:
            inserted = conn.execute(
                f"INSERT INTO users (id, email, full_name, password_hash, status, email_verified, created_at, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}) ON CONFLICT(email) DO NOTHING",
                (
                    user["id"],
                    user["email"],
                    user["full_name"],
                    user["password_hash"],
                    user["status"],
                    user["email_verified"],
                    user["created_at"],
                    user["updated_at"],
                ),
            )
            return user if inserted.rowcount else None

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        p = self._p()
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT id, email, full_name, password_hash, created_at FROM users WHERE email = {p}",
                (email.strip().lower(),),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        p = self._p()
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT id, email, full_name, password_hash, created_at FROM users WHERE id = {p}",
                (user_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def create_session(self, token: str, user_id: str, ttl_seconds: int) -> None:
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO sessions (session_id,user_id,expires_at,created_at) VALUES ({self._ph(4)})",
                (_hash_token(token), user_id, (now + timedelta(seconds=ttl_seconds)).isoformat(), now.isoformat()),
            )

    def session_active(self, token: str) -> bool:
        p = self._p()
        with self._connect() as conn:
            return conn.execute(
                f"SELECT 1 FROM sessions WHERE session_id={p} AND revoked=0 AND expires_at>{p}",
                (_hash_token(token), datetime.now(timezone.utc).isoformat()),
            ).fetchone() is not None

    def revoke_session(self, token: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET revoked=1 WHERE session_id={self._p()}",
                (_hash_token(token),),
            )

    # --- Password Reset Tokens ---
    def create_reset_token(self, user_id: str, raw_token: str, ttl_minutes: int = 30) -> None:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(minutes=ttl_minutes)
        p = self._p()
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO password_reset_tokens (token_hash, user_id, expires_at, used, created_at) VALUES ({p}, {p}, {p}, {p}, {p})",
                (_hash_token(raw_token), user_id, expires.isoformat(), 0, now.isoformat()),
            )

    def reset_password(self, raw_token: str, password_hash: str) -> bool:
        """Consume the token, replace the password and revoke sessions atomically."""
        t_hash = _hash_token(raw_token)
        p = self._p()
        with self._connect() as conn:
            row = conn.execute(
                f"UPDATE password_reset_tokens SET used=1 WHERE token_hash={p} AND used=0 "
                f"AND expires_at>{p} RETURNING user_id",
                (t_hash, datetime.now(timezone.utc).isoformat()),
            ).fetchone()
            if row is None:
                return False
            user_id = row["user_id"]
            conn.execute(f"UPDATE users SET password_hash={p} WHERE id={p}", (password_hash, user_id))
            conn.execute(f"UPDATE sessions SET revoked=1 WHERE user_id={p}", (user_id,))
            conn.execute(f"UPDATE password_reset_tokens SET used=1 WHERE user_id={p}", (user_id,))
            return True

    # --- Predictions (strictly user-scoped) ---
    def save_prediction(self, user_id: str, record: dict[str, Any]) -> None:
        p = self._p()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO predictions (
                    prediction_id, user_id, drug_id, cell_id,
                    predicted_neg_log10_ic50, predicted_ic50_um,
                    model_mode, model_name, payload_json, created_at
                ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                """,
                (
                    record["prediction_id"],
                    user_id,
                    record["drug_id"],
                    record["cell_id"],
                    float(record["predicted_neg_log10_ic50"]),
                    record.get("predicted_ic50_um"),
                    record["model_mode"],
                    record["model_name"],
                    json.dumps(record),
                    record["created_at"],
                ),
            )
            expl = record.get("explanation")
            if expl is not None:
                conn.execute(
                    f"""
                    INSERT INTO explanations (
                        explanation_id, prediction_id, user_id,
                        method, status, payload_json, created_at
                    ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                    """,
                    (
                        str(uuid4()),
                        record["prediction_id"],
                        user_id,
                        str(expl.get("method", "unknown")),
                        str(expl.get("status", "available")),
                        json.dumps(expl),
                        record["created_at"],
                    ),
                )

    def delete_prediction_for_user(self, prediction_id: str, user_id: str) -> bool:
        """Delete a prediction only if owned by user_id; returns True if deleted."""
        p = self._p()
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM predictions WHERE prediction_id = {p} AND user_id = {p}",
                (prediction_id, user_id),
            )
            return int(cur.rowcount or 0) > 0

    def get_explanation_for_user(self, prediction_id: str, user_id: str) -> dict[str, Any] | None:
        """Retrieve stored explanation JSON only if owned by user_id."""
        p = self._p()
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM explanations WHERE prediction_id = {p} AND user_id = {p}",
                (prediction_id, user_id),
            ).fetchone()
        if row is not None:
            return json.loads(str(dict(row)["payload_json"]))
        pred = self.get_prediction_for_user(prediction_id, user_id)
        return pred.get("explanation") if pred else None

    def record_audit_event(
        self, event_type: str, user_id: str | None = None, metadata: dict[str, Any] | None = None
    ) -> None:
        """Persist a non-sensitive security/prediction audit event."""
        p = self._p()
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO audit_events (event_id, user_id, event_type, metadata_json, created_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p})",
                (
                    str(uuid4()),
                    user_id,
                    event_type,
                    json.dumps(metadata or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get_prediction_for_user(self, prediction_id: str, user_id: str) -> dict[str, Any] | None:
        """Retrieve a prediction only if owned by user_id."""
        p = self._p()
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json, user_id FROM predictions WHERE prediction_id = {p}",
                (prediction_id,),
            ).fetchone()
        if row is None:
            return None
        rec = dict(row)
        if str(rec["user_id"]) != str(user_id):
            return None
        return json.loads(str(rec["payload_json"]))

    def list_predictions_for_user(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """List recent predictions belonging strictly to user_id."""
        p = self._p()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT prediction_id, drug_id, cell_id,
                       predicted_neg_log10_ic50, predicted_ic50_um,
                       model_mode, model_name, created_at
                FROM predictions
                WHERE user_id = {p}
                ORDER BY created_at DESC
                LIMIT {p}
                """,
                (user_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]
