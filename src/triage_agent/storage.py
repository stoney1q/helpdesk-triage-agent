"""SQLite persistence layer for logged helpdesk tickets and triage results."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from triage_agent.rules import TriageResult

SCHEMA_VERSION = 1

CREATE_TICKETS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    organisation TEXT NOT NULL,
    ticket_text TEXT NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    summary TEXT NOT NULL,
    first_steps TEXT NOT NULL,
    confidence TEXT NOT NULL,
    needs_human INTEGER NOT NULL CHECK (needs_human IN (0, 1)),
    escalated INTEGER NOT NULL DEFAULT 0 CHECK (escalated IN (0, 1)),
    escalation_file TEXT,
    error_note TEXT,
    model_used TEXT,
    injection_detected INTEGER NOT NULL CHECK (injection_detected IN (0, 1)),
    rule_notes TEXT NOT NULL
)
""".strip()

_INSERT_TICKET_SQL = """
INSERT INTO tickets (
    created_at,
    organisation,
    ticket_text,
    category,
    priority,
    summary,
    first_steps,
    confidence,
    needs_human,
    escalated,
    escalation_file,
    error_note,
    model_used,
    injection_detected,
    rule_notes
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?)
""".strip()

_MARK_ESCALATED_SQL = """
UPDATE tickets
SET escalated = 1, escalation_file = ?
WHERE id = ?
""".strip()

_SELECT_COLUMNS = (
    "id, created_at, organisation, ticket_text, category, priority, summary, "
    "first_steps, confidence, needs_human, escalated, escalation_file, "
    "error_note, model_used, injection_detected, rule_notes"
)

_SELECT_BY_ID_SQL = f"SELECT {_SELECT_COLUMNS} FROM tickets WHERE id = ?"
_SELECT_ALL_SQL = f"SELECT {_SELECT_COLUMNS} FROM tickets ORDER BY id DESC LIMIT ?"
_SELECT_BY_ORG_SQL = (
    f"SELECT {_SELECT_COLUMNS} FROM tickets WHERE organisation = ? ORDER BY id DESC LIMIT ?"
)


class StorageError(RuntimeError):
    """Raised for database schema mismatches, missing records, or storage errors."""


@dataclass(frozen=True)
class StoredTicket:
    """Typed representation of a single row in the tickets SQLite table."""

    id: int
    created_at: str
    organisation: str
    ticket_text: str
    category: str
    priority: str
    summary: str
    first_steps: tuple[str, ...]
    confidence: str
    needs_human: bool
    escalated: bool
    escalation_file: str | None
    error_note: str | None
    model_used: str | None
    injection_detected: bool
    rule_notes: tuple[str, ...]


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection that commits on success, rolls back on error, and closes."""
    conn = sqlite3.connect(Path(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _get_user_version(conn: sqlite3.Connection) -> int:
    """Return the database PRAGMA user_version integer."""
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def _ensure_compatible_version(conn: sqlite3.Connection, db_path: Path) -> None:
    """Refuse to operate on a database whose schema version differs from SCHEMA_VERSION."""
    version = _get_user_version(conn)
    if version != SCHEMA_VERSION:
        raise StorageError(
            f"Unsupported database schema version {version} in '{db_path}'. "
            f"Expected version {SCHEMA_VERSION}."
        )


def _row_to_stored_ticket(row: sqlite3.Row) -> StoredTicket:
    """Convert a sqlite3.Row into a typed StoredTicket."""
    first_steps = json.loads(row["first_steps"])
    rule_notes = json.loads(row["rule_notes"])
    return StoredTicket(
        id=int(row["id"]),
        created_at=str(row["created_at"]),
        organisation=str(row["organisation"]),
        ticket_text=str(row["ticket_text"]),
        category=str(row["category"]),
        priority=str(row["priority"]),
        summary=str(row["summary"]),
        first_steps=tuple(str(step) for step in first_steps),
        confidence=str(row["confidence"]),
        needs_human=bool(row["needs_human"]),
        escalated=bool(row["escalated"]),
        escalation_file=None if row["escalation_file"] is None else str(row["escalation_file"]),
        error_note=None if row["error_note"] is None else str(row["error_note"]),
        model_used=None if row["model_used"] is None else str(row["model_used"]),
        injection_detected=bool(row["injection_detected"]),
        rule_notes=tuple(str(note) for note in rule_notes),
    )


def init_db(path: Path) -> None:
    """Create the parent folder and tickets table if missing; safe to call repeatedly."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with _connect(db_path) as conn:
        version = _get_user_version(conn)
        if version == 0:
            existing_tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing_tables:
                raise StorageError(
                    f"Unsupported database schema version 0 with existing tables in '{db_path}'. "
                    f"Expected version {SCHEMA_VERSION}."
                )
            conn.execute(CREATE_TICKETS_TABLE_SQL)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == SCHEMA_VERSION:
            conn.execute(CREATE_TICKETS_TABLE_SQL)
        else:
            raise StorageError(
                f"Unsupported database schema version {version} in '{db_path}'. "
                f"Expected version {SCHEMA_VERSION}."
            )


def save_ticket(
    path: Path,
    organisation: str,
    ticket_text: str,
    result: TriageResult,
) -> int:
    """Persist a ticket and its TriageResult, returning the newly created ticket id."""
    db_path = Path(path)
    if not db_path.is_file():
        raise StorageError(f"Database file not found: '{db_path}'. Call init_db first.")

    created_at = datetime.now(timezone.utc).isoformat()
    first_steps_json = json.dumps(list(result.first_steps))
    rule_notes_json = json.dumps(list(result.rule_notes))

    with _connect(db_path) as conn:
        _ensure_compatible_version(conn, db_path)
        cursor = conn.execute(
            _INSERT_TICKET_SQL,
            (
                created_at,
                organisation,
                ticket_text,
                result.category,
                result.priority,
                result.summary,
                first_steps_json,
                result.confidence,
                int(result.needs_human),
                result.error_note,
                result.model_used,
                int(result.injection_detected),
                rule_notes_json,
            ),
        )
        if cursor.lastrowid is None:
            raise StorageError("Failed to retrieve inserted ticket id.")
        return int(cursor.lastrowid)


def mark_escalated(path: Path, ticket_id: int, escalation_file: str | Path) -> None:
    """Mark a logged ticket as escalated and record the saved draft file path."""
    db_path = Path(path)
    if not db_path.is_file():
        raise StorageError(f"Database file not found: '{db_path}'. Call init_db first.")

    with _connect(db_path) as conn:
        _ensure_compatible_version(conn, db_path)
        cursor = conn.execute(_MARK_ESCALATED_SQL, (str(escalation_file), ticket_id))
        if cursor.rowcount == 0:
            raise StorageError(f"Ticket id {ticket_id} was not found in '{db_path}'.")


def get_ticket(path: Path, ticket_id: int) -> StoredTicket | None:
    """Fetch a stored ticket by id, returning None if it does not exist."""
    db_path = Path(path)
    if not db_path.is_file():
        raise StorageError(f"Database file not found: '{db_path}'. Call init_db first.")

    with _connect(db_path) as conn:
        _ensure_compatible_version(conn, db_path)
        row = conn.execute(_SELECT_BY_ID_SQL, (ticket_id,)).fetchone()
        if row is None:
            return None
        return _row_to_stored_ticket(row)


def list_tickets(
    path: Path,
    limit: int = 50,
    organisation: str | None = None,
) -> list[StoredTicket]:
    """Return stored tickets ordered newest first, optionally filtered by organisation."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer.")

    db_path = Path(path)
    if not db_path.is_file():
        raise StorageError(f"Database file not found: '{db_path}'. Call init_db first.")

    with _connect(db_path) as conn:
        _ensure_compatible_version(conn, db_path)
        if organisation is None:
            rows = conn.execute(_SELECT_ALL_SQL, (limit,)).fetchall()
        else:
            rows = conn.execute(_SELECT_BY_ORG_SQL, (organisation, limit)).fetchall()
        return [_row_to_stored_ticket(row) for row in rows]
