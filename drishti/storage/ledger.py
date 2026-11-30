"""
DRISHTI Storage — Local SQLite Session Ledger.
Milestone 2.3 Implementation.

Provides single-file local SQLite storage for classroom session metadata
and chronological activity classifications.

ETHICAL CHARTER & CONSTRAINTS:
- Stores room-level operational activity categories and timestamps only.
- ZERO student names, faces, voices, or biometric/identifiable markers.
- Operates entirely locally with standard library sqlite3; ZERO cloud or remote dependencies.
"""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

from drishti.core.types import DataSource
from drishti.engine.rules import ActivityCategory


@dataclass(frozen=True)
class SessionRecord:
    """Metadata record for a classroom observation session."""
    session_id: str
    title: str
    created_at: float
    data_source: DataSource


@dataclass(frozen=True)
class ClassificationRecord:
    """Chronological activity classification record."""
    id: Optional[int]
    session_id: str
    timestamp_seconds: float
    activity_category: ActivityCategory
    data_source: DataSource


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    data_source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS classifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp_seconds REAL NOT NULL,
    activity_category TEXT NOT NULL,
    data_source TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_classifications_session_time 
ON classifications(session_id, timestamp_seconds);
"""


class SessionLedger:
    """
    Local SQLite session ledger for recording and querying classroom activity telemetry.
    """

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Initializes tables and indexes."""
        with self._conn:
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        """Closes the underlying database connection."""
        if self._conn:
            self._conn.close()

    def __enter__(self) -> SessionLedger:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def create_session(
        self,
        session_id: str,
        title: str = "",
        data_source: Union[DataSource, str] = DataSource.SYNTHETIC_SIMULATION,
        created_at: Optional[float] = None,
    ) -> SessionRecord:
        """
        Creates a new classroom session in the ledger.

        Raises:
            ValueError: If session_id is empty or session_id already exists.
            TypeError: If arguments are of invalid type.
        """
        if not isinstance(session_id, str):
            raise TypeError(f"session_id must be str, got {type(session_id).__name__}")
        session_id_clean = session_id.strip()
        if not session_id_clean:
            raise ValueError("session_id cannot be empty or whitespace only")

        if not isinstance(title, str):
            raise TypeError(f"title must be str, got {type(title).__name__}")

        if isinstance(data_source, str):
            try:
                ds_enum = DataSource(data_source)
            except ValueError:
                raise ValueError(f"Invalid data_source: {data_source}")
        elif isinstance(data_source, DataSource):
            ds_enum = data_source
        else:
            raise TypeError(f"data_source must be DataSource or str, got {type(data_source).__name__}")

        ts = time.time() if created_at is None else float(created_at)
        if math.isnan(ts) or math.isinf(ts) or ts < 0.0:
            raise ValueError(f"created_at must be a valid non-negative timestamp, got {ts}")

        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO sessions (session_id, title, created_at, data_source) VALUES (?, ?, ?, ?)",
                    (session_id_clean, title, ts, ds_enum.value),
                )
        except sqlite3.IntegrityError as err:
            raise ValueError(f"Session with id '{session_id_clean}' already exists") from err

        return SessionRecord(
            session_id=session_id_clean,
            title=title,
            created_at=ts,
            data_source=ds_enum,
        )

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        """Retrieves session metadata by ID."""
        if not isinstance(session_id, str):
            raise TypeError("session_id must be str")
        cursor = self._conn.execute(
            "SELECT session_id, title, created_at, data_source FROM sessions WHERE session_id = ?",
            (session_id.strip(),),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return SessionRecord(
            session_id=row["session_id"],
            title=row["title"],
            created_at=row["created_at"],
            data_source=DataSource(row["data_source"]),
        )

    def list_sessions(self) -> List[SessionRecord]:
        """Lists all registered classroom sessions."""
        cursor = self._conn.execute(
            "SELECT session_id, title, created_at, data_source FROM sessions ORDER BY created_at ASC"
        )
        return [
            SessionRecord(
                session_id=row["session_id"],
                title=row["title"],
                created_at=row["created_at"],
                data_source=DataSource(row["data_source"]),
            )
            for row in cursor.fetchall()
        ]

    def record_classification(
        self,
        session_id: str,
        timestamp_seconds: float,
        activity_category: Union[ActivityCategory, str],
        data_source: Optional[Union[DataSource, str]] = None,
    ) -> ClassificationRecord:
        """
        Records an observable activity classification in a session.

        Raises:
            ValueError: If session does not exist, timestamp is invalid, or category is invalid.
            TypeError: If argument types are invalid.
        """
        if not isinstance(session_id, str):
            raise TypeError("session_id must be str")
        session_id_clean = session_id.strip()

        session = self.get_session(session_id_clean)
        if session is None:
            raise ValueError(f"Session with id '{session_id_clean}' does not exist")

        if not isinstance(timestamp_seconds, (int, float)):
            raise TypeError("timestamp_seconds must be a number")
        ts = float(timestamp_seconds)
        if math.isnan(ts) or math.isinf(ts) or ts < 0.0:
            raise ValueError(f"timestamp_seconds must be a valid non-negative float, got {ts}")

        if isinstance(activity_category, str):
            try:
                cat_enum = ActivityCategory(activity_category)
            except ValueError:
                raise ValueError(f"Invalid activity_category: {activity_category}")
        elif isinstance(activity_category, ActivityCategory):
            cat_enum = activity_category
        else:
            raise TypeError(f"activity_category must be ActivityCategory or str, got {type(activity_category).__name__}")

        if data_source is None:
            ds_enum = session.data_source
        elif isinstance(data_source, str):
            try:
                ds_enum = DataSource(data_source)
            except ValueError:
                raise ValueError(f"Invalid data_source: {data_source}")
        elif isinstance(data_source, DataSource):
            ds_enum = data_source
        else:
            raise TypeError(f"data_source must be DataSource or str, got {type(data_source).__name__}")

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO classifications (session_id, timestamp_seconds, activity_category, data_source)
                VALUES (?, ?, ?, ?)
                """,
                (session_id_clean, ts, cat_enum.value, ds_enum.value),
            )
            record_id = cursor.lastrowid

        return ClassificationRecord(
            id=record_id,
            session_id=session_id_clean,
            timestamp_seconds=ts,
            activity_category=cat_enum,
            data_source=ds_enum,
        )

    def record_classifications(
        self,
        records: Sequence[Union[ClassificationRecord, tuple]],
    ) -> int:
        """
        Batch records multiple activity classifications for high-throughput logging.
        """
        if not records:
            return 0

        # Validate and prepare rows
        rows = []
        for r in records:
            if isinstance(r, ClassificationRecord):
                rows.append((r.session_id, r.timestamp_seconds, r.activity_category.value, r.data_source.value))
            elif isinstance(r, (list, tuple)) and len(r) >= 3:
                s_id, ts, cat = r[0], float(r[1]), r[2]
                ds = r[3] if len(r) > 3 and r[3] is not None else DataSource.SYNTHETIC_SIMULATION
                cat_val = cat.value if isinstance(cat, ActivityCategory) else ActivityCategory(cat).value
                ds_val = ds.value if isinstance(ds, DataSource) else DataSource(ds).value
                if ts < 0.0 or math.isnan(ts) or math.isinf(ts):
                    raise ValueError(f"Invalid timestamp: {ts}")
                rows.append((s_id, ts, cat_val, ds_val))
            else:
                raise TypeError(f"Invalid record format: {r}")

        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO classifications (session_id, timestamp_seconds, activity_category, data_source)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

        return len(rows)

    def get_session_classifications(
        self,
        session_id: str,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> List[ClassificationRecord]:
        """
        Retrieves ordered activity history for a session, optionally bounded by time interval.
        """
        if not isinstance(session_id, str):
            raise TypeError("session_id must be str")
        session_id_clean = session_id.strip()

        query = "SELECT id, session_id, timestamp_seconds, activity_category, data_source FROM classifications WHERE session_id = ?"
        params: List[Union[str, float]] = [session_id_clean]

        if start_time is not None:
            query += " AND timestamp_seconds >= ?"
            params.append(float(start_time))
        if end_time is not None:
            query += " AND timestamp_seconds <= ?"
            params.append(float(end_time))

        query += " ORDER BY timestamp_seconds ASC, id ASC"

        cursor = self._conn.execute(query, params)
        return [
            ClassificationRecord(
                id=row["id"],
                session_id=row["session_id"],
                timestamp_seconds=row["timestamp_seconds"],
                activity_category=ActivityCategory(row["activity_category"]),
                data_source=DataSource(row["data_source"]),
            )
            for row in cursor.fetchall()
        ]
