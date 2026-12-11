"""Tiny SQLite store for prediction history (stdlib only, no ORM)."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class PredictionStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       created_at TEXT NOT NULL,
                       kind TEXT NOT NULL,
                       prediction TEXT NOT NULL,
                       score REAL NOT NULL,
                       details TEXT NOT NULL
                   )"""
            )

    def add(self, kind: str, prediction: str, score: float, details: dict) -> None:
        # NOTE: uploaded images are never stored, only the label/score and small metadata.
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO predictions (created_at, kind, prediction, score, details) VALUES (?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, prediction, score, json.dumps(details)),
            )

    def recent(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(r), "details": json.loads(r["details"])} for r in rows]
