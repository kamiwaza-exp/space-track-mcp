"""Persistent investigation case store. SQLite-backed for case management."""

import json
import logging
import os
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(os.environ.get("SPACE_TRACK_CASE_DB", "")) or (
    Path.home() / ".cache" / "space-track-mcp" / "cases.db"
)


@dataclass
class CaseObject:
    """Satellite or object added to a case."""

    norad_cat_id: int
    object_name: str | None = None
    added_at: str | None = None


@dataclass
class CaseNote:
    """Analyst or agent note."""

    content: str
    source: str = "agent"  # agent | analyst
    created_at: str | None = None


@dataclass
class CaseHypothesis:
    """Hypothesis with expected observable behaviors."""

    hypothesis: str
    expected_observables: list[str] = field(default_factory=list)
    confidence: float = 0.0
    created_at: str | None = None


@dataclass
class CaseEvent:
    """Event entry for timeline (TLE update, maneuver, proximity, note)."""

    event_type: str  # tle_update | maneuver | proximity | note | hypothesis
    time_utc: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class Case:
    """Investigation case."""

    case_id: str
    title: str
    description: str = ""
    created_at: str | None = None
    updated_at: str | None = None
    objects: list[CaseObject] = field(default_factory=list)
    notes: list[CaseNote] = field(default_factory=list)
    hypotheses: list[CaseHypothesis] = field(default_factory=list)
    evidence_artifacts: list[dict[str, Any]] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class CaseStore:
    """SQLite-backed case store."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._path = Path(db_path or _DEFAULT_DB_PATH)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS case_objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    norad_cat_id INTEGER NOT NULL,
                    object_name TEXT,
                    added_at TEXT,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );
                CREATE TABLE IF NOT EXISTS case_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT DEFAULT 'agent',
                    created_at TEXT,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );
                CREATE TABLE IF NOT EXISTS case_hypotheses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    expected_observables TEXT, -- JSON array
                    confidence REAL DEFAULT 0,
                    created_at TEXT,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );
                CREATE TABLE IF NOT EXISTS case_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    time_utc TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload TEXT, -- JSON
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );
                CREATE TABLE IF NOT EXISTS case_artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    payload TEXT NOT NULL, -- JSON
                    created_at TEXT,
                    FOREIGN KEY (case_id) REFERENCES cases(case_id)
                );
                CREATE INDEX IF NOT EXISTS idx_case_objects_case ON case_objects(case_id);
                CREATE INDEX IF NOT EXISTS idx_case_notes_case ON case_notes(case_id);
                CREATE INDEX IF NOT EXISTS idx_case_hypotheses_case ON case_hypotheses(case_id);
                CREATE INDEX IF NOT EXISTS idx_case_events_case ON case_events(case_id);
            """)

    def create_case(self, title: str, description: str = "") -> str:
        """Create a new case. Returns case_id."""
        case_id = str(uuid.uuid4())[:8]
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO cases (case_id, title, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (case_id, title, description, now, now),
            )
        return case_id

    def get_case(self, case_id: str) -> Case | None:
        """Load a case by ID."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if not row:
                return None
            objects = []
            for r in conn.execute(
                "SELECT norad_cat_id, object_name, added_at FROM case_objects WHERE case_id = ? ORDER BY added_at",
                (case_id,),
            ):
                objects.append(CaseObject(norad_cat_id=r[0], object_name=r[1], added_at=r[2]))
            notes = []
            for r in conn.execute(
                "SELECT content, source, created_at FROM case_notes WHERE case_id = ? ORDER BY created_at",
                (case_id,),
            ):
                notes.append(CaseNote(content=r[0], source=r[1], created_at=r[2]))
            hypotheses = []
            for r in conn.execute(
                "SELECT hypothesis, expected_observables, confidence, created_at FROM case_hypotheses WHERE case_id = ? ORDER BY created_at",
                (case_id,),
            ):
                obs = json.loads(r[1]) if r[1] else []
                hypotheses.append(
                    CaseHypothesis(hypothesis=r[0], expected_observables=obs, confidence=r[2] or 0, created_at=r[3])
                )
            artifacts = []
            for r in conn.execute(
                "SELECT artifact_type, payload FROM case_artifacts WHERE case_id = ? ORDER BY created_at",
                (case_id,),
            ):
                artifacts.append({"artifact_type": r[0], "payload": json.loads(r[1]) if r[1] else {}})
            return Case(
                case_id=row["case_id"],
                title=row["title"],
                description=row["description"] or "",
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                objects=objects,
                notes=notes,
                hypotheses=hypotheses,
                evidence_artifacts=artifacts,
            )

    def add_object(self, case_id: str, norad_cat_id: int, object_name: str | None = None) -> bool:
        """Add a satellite to a case."""
        with self._conn() as conn:
            cur = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,))
            if not cur.fetchone():
                return False
            now = _now_iso()
            conn.execute(
                "INSERT INTO case_objects (case_id, norad_cat_id, object_name, added_at) VALUES (?, ?, ?, ?)",
                (case_id, norad_cat_id, object_name or f"NORAD {norad_cat_id}", now),
            )
            conn.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (now, case_id))
        return True

    def add_note(self, case_id: str, content: str, source: str = "agent") -> bool:
        """Add an analyst or agent note."""
        with self._conn() as conn:
            cur = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,))
            if not cur.fetchone():
                return False
            now = _now_iso()
            conn.execute(
                "INSERT INTO case_notes (case_id, content, source, created_at) VALUES (?, ?, ?, ?)",
                (case_id, content, source, now),
            )
            conn.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (now, case_id))
        return True

    def add_hypothesis(
        self,
        case_id: str,
        hypothesis: str,
        expected_observables: list[str] | None = None,
        confidence: float = 0.0,
    ) -> bool:
        """Add a hypothesis and expected observable behaviors."""
        with self._conn() as conn:
            cur = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,))
            if not cur.fetchone():
                return False
            now = _now_iso()
            obs_json = json.dumps(expected_observables or [])
            conn.execute(
                "INSERT INTO case_hypotheses (case_id, hypothesis, expected_observables, confidence, created_at) VALUES (?, ?, ?, ?, ?)",
                (case_id, hypothesis, obs_json, confidence, now),
            )
            conn.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (now, case_id))
        return True

    def add_event(self, case_id: str, event_type: str, time_utc: str, summary: str, payload: dict | None = None) -> bool:
        """Add a timeline event."""
        with self._conn() as conn:
            cur = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,))
            if not cur.fetchone():
                return False
            conn.execute(
                "INSERT INTO case_events (case_id, event_type, time_utc, summary, payload) VALUES (?, ?, ?, ?, ?)",
                (case_id, event_type, time_utc, summary, json.dumps(payload or {})),
            )
        return True

    def add_artifact(self, case_id: str, artifact_type: str, payload: dict) -> bool:
        """Add an evidence artifact (e.g. maneuver_report, rpo_report)."""
        with self._conn() as conn:
            cur = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,))
            if not cur.fetchone():
                return False
            now = _now_iso()
            conn.execute(
                "INSERT INTO case_artifacts (case_id, artifact_type, payload, created_at) VALUES (?, ?, ?, ?)",
                (case_id, artifact_type, json.dumps(payload), now),
            )
        return True

    def list_cases(self) -> list[dict[str, Any]]:
        """List all cases (id, title, created_at, updated_at)."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT case_id, title, description, created_at, updated_at FROM cases ORDER BY updated_at DESC"
            ).fetchall()
            return [
                {
                    "case_id": r[0],
                    "title": r[1],
                    "description": r[2] or "",
                    "created_at": r[3],
                    "updated_at": r[4],
                }
                for r in rows
            ]


# Module-level store (set in server main)
_store: CaseStore | None = None


def get_case_store() -> CaseStore:
    """Get the global case store. Creates default if not set."""
    global _store
    if _store is None:
        _store = CaseStore()
    return _store


def set_case_store(store: CaseStore) -> None:
    """Set the global case store (for testing or custom path)."""
    global _store
    _store = store
