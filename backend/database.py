"""SQLite persistence layer for saving and browsing resume matching history."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "matcher.db"


def get_db_path() -> Path:
    env_path = os.getenv("DATABASE_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        return p if p.is_absolute() else (BASE_DIR / p)
    return DEFAULT_DB_PATH


def init_db(db_path: Path | None = None) -> Path:
    """Ensure the SQLite history table exists, falling back to temp dir if workspace is read-only."""
    target = db_path or get_db_path()
    for candidate in (target, Path(tempfile.gettempdir()) / "talentpulse_matcher.db"):
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(candidate)) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analyses (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        candidate_name TEXT NOT NULL,
                        resume_filename TEXT NOT NULL,
                        predicted_category TEXT NOT NULL,
                        job_title TEXT NOT NULL,
                        overall_score REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        mode TEXT NOT NULL DEFAULT 'single',
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            return candidate
        except Exception:
            continue
    return target


def save_analysis(payload: dict[str, Any], mode: str = "single", db_path: Path | None = None) -> int:
    """Insert an analysis report into SQLite and return its row id."""
    target = init_db(db_path)
    resume = payload.get("resume", {})
    contact = resume.get("contact", {})
    role_pred = payload.get("role_prediction", {})

    if mode == "multi":
        results = payload.get("comparisons", [])
        top = results[0] if results else {}
        job_title = f"Multi-JD ({len(results)} roles): {top.get('job_title', 'Comparison')}"
        overall_score = float(top.get("overall_score", 0.0))
        verdict = str(top.get("verdict", "Multi-Compare"))
    else:
        match = payload.get("match", {})
        job_title = str(match.get("job_title", "Target Role"))
        overall_score = float(match.get("overall_score", 0.0))
        verdict = str(match.get("verdict", "Partial Match"))

    created_at = datetime.now(timezone.utc).isoformat()
    candidate_name = str(contact.get("name") or "Candidate")
    filename = str(resume.get("filename") or "resume.txt")
    predicted_cat = str(role_pred.get("predicted_category") or "General")

    with sqlite3.connect(str(target)) as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                created_at, candidate_name, resume_filename, predicted_category,
                job_title, overall_score, verdict, mode, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                candidate_name,
                filename,
                predicted_cat,
                job_title,
                overall_score,
                verdict,
                mode,
                json.dumps(payload),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_analyses(limit: int = 30, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return recent saved analysis summaries (newest first)."""
    target = init_db(db_path)
    with sqlite3.connect(str(target)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, candidate_name, resume_filename, predicted_category,
                   job_title, overall_score, verdict, mode
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_analysis_by_id(analysis_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Load full saved analysis JSON by database id."""
    target = init_db(db_path)
    with sqlite3.connect(str(target)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, created_at, mode, payload_json FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    if not row:
        return None
    data = json.loads(row["payload_json"])
    data["history_id"] = row["id"]
    data["saved_at"] = row["created_at"]
    data["mode"] = row["mode"]
    return data


def delete_analysis(analysis_id: int, db_path: Path | None = None) -> bool:
    """Delete an analysis row from SQLite."""
    target = init_db(db_path)
    with sqlite3.connect(str(target)) as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
        return cur.rowcount > 0
