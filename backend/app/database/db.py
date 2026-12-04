"""Modular SQLite repository for storing prediction history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class PredictionRepository:
    """SQLite-backed store for PathDSP-X predictions (PostgreSQL-ready interface)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create prediction history table if it does not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    drug_id TEXT NOT NULL,
                    cell_id TEXT NOT NULL,
                    predicted_neg_log10_ic50 REAL NOT NULL,
                    predicted_ic50_um REAL,
                    model_mode TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC)"
            )

    def save(self, record: dict[str, Any]) -> None:
        """Persist a single prediction record and full response payload."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, drug_id, cell_id,
                    predicted_neg_log10_ic50, predicted_ic50_um,
                    model_mode, model_name, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["prediction_id"],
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

    def get(self, prediction_id: str) -> dict[str, Any] | None:
        """Retrieve a stored prediction record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM predictions WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(str(row["payload_json"]))

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        """List most recent prediction summaries."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT prediction_id, drug_id, cell_id,
                       predicted_neg_log10_ic50, predicted_ic50_um,
                       model_mode, model_name, created_at
                FROM predictions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
