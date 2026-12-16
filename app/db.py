"""SQLite persistence layer and township reference data loader."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional


@dataclass(frozen=True)
class TownshipData:
    """Static reference data loaded from township.json."""

    as_of: str
    categories: dict[str, dict[str, Any]]
    blocks: dict[str, dict[str, Any]]
    residents: dict[str, dict[str, Any]]
    staff: list[dict[str, Any]]
    staff_by_id: dict[str, dict[str, Any]]
    initial_complaints: list[dict[str, Any]]


def load_township_data(township_path: Path) -> TownshipData:
    """Load and index township.json reference metadata."""
    raw = json.loads(township_path.read_text(encoding="utf-8"))
    categories = {c["category"]: c for c in raw["categories"]}
    blocks = {b["block"]: b for b in raw["blocks"]}
    residents = {r["resident_id"]: r for r in raw["residents"]}
    staff_list = list(raw["staff"])
    staff_by_id = {s["staff_id"]: s for s in staff_list}
    return TownshipData(
        as_of=raw["as_of"],
        categories=categories,
        blocks=blocks,
        residents=residents,
        staff=staff_list,
        staff_by_id=staff_by_id,
        initial_complaints=list(raw["complaints"]),
    )


class Database:
    """Thread-safe SQLite store for complaints, actions, and conversation memory."""

    def __init__(self, db_path: Path, township_path: Path) -> None:
        self.db_path = db_path
        self.township_path = township_path
        self.township = load_township_data(township_path)
        self._lock = threading.RLock()
        self.init_if_needed()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _create_tables(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS complaints (
                complaint_id TEXT PRIMARY KEY,
                resident_id TEXT NOT NULL,
                followers_json TEXT NOT NULL,
                category TEXT NOT NULL,
                block TEXT NOT NULL,
                place TEXT NOT NULL,
                flat TEXT,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                priority TEXT NOT NULL,
                assigned_to TEXT NOT NULL,
                created_at TEXT NOT NULL,
                due_by TEXT NOT NULL,
                resolved_at TEXT,
                reopen_count INTEGER NOT NULL DEFAULT 0,
                callback_number TEXT,
                feedback_json TEXT,
                needs_human INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                resident_id TEXT NOT NULL,
                tool TEXT NOT NULL,
                complaint_id TEXT,
                result TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                resident_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            );
            """
        )

    def init_if_needed(self) -> None:
        """Create schema and seed sample complaints if database is empty."""
        with self._lock:
            with self._connect() as conn:
                self._create_tables(conn)
                row = conn.execute("SELECT COUNT(*) AS cnt FROM complaints").fetchone()
                if row is None or row["cnt"] == 0:
                    self._seed_initial_complaints(conn)

    def reset(self) -> int:
        """Reset all tables and reload sample complaints from township.json."""
        self.township = load_township_data(self.township_path)
        with self._lock:
            with self._connect() as conn:
                self._create_tables(conn)
                conn.execute("DELETE FROM complaints")
                conn.execute("DELETE FROM actions")
                conn.execute("DELETE FROM messages")
                self._seed_initial_complaints(conn)
                return len(self.township.initial_complaints)

    def _seed_initial_complaints(self, conn: sqlite3.Connection) -> None:
        for c in self.township.initial_complaints:
            cat_info = self.township.categories.get(c["category"], {})
            feedback = c.get("feedback")
            needs_human = bool(
                cat_info.get("needs_human", False)
                or c.get("reopen_count", 0) >= 2
                or (feedback is not None and feedback.get("rating", 5) <= 2)
            )
            conn.execute(
                """
                INSERT INTO complaints (
                    complaint_id, resident_id, followers_json, category, block,
                    place, flat, description, status, priority, assigned_to,
                    created_at, due_by, resolved_at, reopen_count,
                    callback_number, feedback_json, needs_human
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c["complaint_id"],
                    c["resident_id"],
                    json.dumps(c["followers"]),
                    c["category"],
                    c["block"],
                    c["place"],
                    c.get("flat"),
                    c["description"],
                    c["status"],
                    c["priority"],
                    c["assigned_to"],
                    c["created_at"],
                    c["due_by"],
                    c.get("resolved_at"),
                    int(c.get("reopen_count", 0)),
                    c.get("callback_number"),
                    json.dumps(feedback) if feedback is not None else None,
                    1 if needs_human else 0,
                ),
            )

    @staticmethod
    def _row_to_complaint(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "complaint_id": row["complaint_id"],
            "resident_id": row["resident_id"],
            "followers": json.loads(row["followers_json"]),
            "category": row["category"],
            "block": row["block"],
            "place": row["place"],
            "flat": row["flat"],
            "description": row["description"],
            "status": row["status"],
            "priority": row["priority"],
            "assigned_to": row["assigned_to"],
            "created_at": row["created_at"],
            "due_by": row["due_by"],
            "resolved_at": row["resolved_at"],
            "reopen_count": row["reopen_count"],
            "callback_number": row["callback_number"],
            "feedback": json.loads(row["feedback_json"]) if row["feedback_json"] else None,
            "needs_human": bool(row["needs_human"]),
        }

    def get_complaint_raw(self, complaint_id: str) -> Optional[dict[str, Any]]:
        """Fetch raw complaint by ID (internal use; callers must enforce ownership)."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM complaints WHERE UPPER(complaint_id) = UPPER(?)",
                (complaint_id.strip(),),
            ).fetchone()
            return self._row_to_complaint(row) if row else None

    def list_all_complaints_raw(self) -> list[dict[str, Any]]:
        """Fetch all complaints ordered by complaint_id (internal use only)."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM complaints ORDER BY complaint_id ASC"
            ).fetchall()
            return [self._row_to_complaint(r) for r in rows]

    def next_complaint_id(self) -> str:
        """Generate the next sequential T-XXXX complaint ID."""
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT complaint_id FROM complaints").fetchall()
            max_num = 1000
            for r in rows:
                cid = str(r["complaint_id"])
                if cid.upper().startswith("T-") and cid[2:].isdigit():
                    max_num = max(max_num, int(cid[2:]))
            return f"T-{max_num + 1}"

    def insert_complaint(self, complaint: dict[str, Any]) -> None:
        """Persist a newly created complaint."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO complaints (
                    complaint_id, resident_id, followers_json, category, block,
                    place, flat, description, status, priority, assigned_to,
                    created_at, due_by, resolved_at, reopen_count,
                    callback_number, feedback_json, needs_human
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    complaint["complaint_id"],
                    complaint["resident_id"],
                    json.dumps(complaint["followers"]),
                    complaint["category"],
                    complaint["block"],
                    complaint["place"],
                    complaint.get("flat"),
                    complaint["description"],
                    complaint["status"],
                    complaint["priority"],
                    complaint["assigned_to"],
                    complaint["created_at"],
                    complaint["due_by"],
                    complaint.get("resolved_at"),
                    int(complaint.get("reopen_count", 0)),
                    complaint.get("callback_number"),
                    json.dumps(complaint["feedback"]) if complaint.get("feedback") is not None else None,
                    1 if complaint.get("needs_human") else 0,
                ),
            )

    def update_followers(self, complaint_id: str, followers: list[str]) -> None:
        """Update followers list for a complaint."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE complaints SET followers_json = ? WHERE complaint_id = ?",
                (json.dumps(followers), complaint_id),
            )

    def update_reopen(
        self,
        complaint_id: str,
        status: str,
        reopen_count: int,
        due_by: str,
        needs_human: bool,
    ) -> None:
        """Update complaint status/reopen_count/due_by/needs_human on reopen."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE complaints
                SET status = ?, reopen_count = ?, due_by = ?, needs_human = ?
                WHERE complaint_id = ?
                """,
                (status, reopen_count, due_by, 1 if needs_human else 0, complaint_id),
            )

    def update_feedback(
        self,
        complaint_id: str,
        feedback: dict[str, Any],
        needs_human: bool,
    ) -> None:
        """Persist feedback and needs_human flag on a complaint."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE complaints
                SET feedback_json = ?, needs_human = ?
                WHERE complaint_id = ?
                """,
                (json.dumps(feedback), 1 if needs_human else 0, complaint_id),
            )

    def record_action(
        self,
        resident_id: str,
        tool: str,
        complaint_id: Optional[str],
        result: str,
        reason: Optional[str],
        created_at: str,
    ) -> None:
        """Append an action history item for a resident."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO actions (resident_id, tool, complaint_id, result, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (resident_id, tool, complaint_id, result, reason, created_at),
            )

    def list_actions(self, resident_id: str) -> list[dict[str, Any]]:
        """Return a resident's action history, newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tool, complaint_id, result, reason, created_at
                FROM actions
                WHERE resident_id = ?
                ORDER BY id DESC
                """,
                (resident_id,),
            ).fetchall()
            return [
                {
                    "tool": r["tool"],
                    "complaint_id": r["complaint_id"],
                    "result": r["result"],
                    "reason": r["reason"],
                    "time": r["created_at"],
                }
                for r in rows
            ]

    def get_recent_messages(self, resident_id: str, limit: int = 10) -> list[dict[str, str]]:
        """Fetch recent conversation messages for a resident in chronological order."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM (
                    SELECT id, role, content
                    FROM messages
                    WHERE resident_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (resident_id, limit),
            ).fetchall()
            return [{"role": r["role"], "content": r["content"]} for r in rows]

    def append_messages(self, resident_id: str, user_msg: str, assistant_msg: str) -> None:
        """Save a user/assistant turn in conversation memory."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (resident_id, role, content) VALUES (?, 'user', ?)",
                (resident_id, user_msg),
            )
            conn.execute(
                "INSERT INTO messages (resident_id, role, content) VALUES (?, 'assistant', ?)",
                (resident_id, assistant_msg),
            )
