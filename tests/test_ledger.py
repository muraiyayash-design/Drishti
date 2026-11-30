"""
DRISHTI Session Ledger Tests — Milestone 2.3.
Tests SQLite session creation, classification recording, history retrieval,
input validation, and persistence across database reopens.
"""

import math
import pytest
from pathlib import Path

from drishti.core.types import DataSource
from drishti.engine.rules import ActivityCategory
from drishti.storage.ledger import (
    ClassificationRecord,
    SessionLedger,
    SessionRecord,
)


class TestSessionLedger:
    """Comprehensive test suite for local SQLite SessionLedger."""

    def test_create_and_get_session(self) -> None:
        """Create a session and retrieve it by ID."""
        with SessionLedger(":memory:") as ledger:
            session = ledger.create_session(
                session_id="CLASS_2026_A",
                title="Physics Lecture Hall B",
                data_source=DataSource.SYNTHETIC_SIMULATION,
                created_at=1700000000.0,
            )
            assert session.session_id == "CLASS_2026_A"
            assert session.title == "Physics Lecture Hall B"
            assert session.created_at == 1700000000.0
            assert session.data_source == DataSource.SYNTHETIC_SIMULATION

            retrieved = ledger.get_session("CLASS_2026_A")
            assert retrieved is not None
            assert retrieved.session_id == "CLASS_2026_A"
            assert retrieved.title == "Physics Lecture Hall B"
            assert retrieved.created_at == 1700000000.0
            assert retrieved.data_source == DataSource.SYNTHETIC_SIMULATION

    def test_create_session_with_string_data_source(self) -> None:
        """Create a session passing a string as data_source."""
        with SessionLedger(":memory:") as ledger:
            session = ledger.create_session(
                session_id="CLASS_STR",
                data_source="HARDWARE_SENSOR",
            )
            assert session.data_source == DataSource.HARDWARE_SENSOR

    def test_get_nonexistent_session_returns_none(self) -> None:
        """Querying a non-existent session ID returns None."""
        with SessionLedger(":memory:") as ledger:
            assert ledger.get_session("DOES_NOT_EXIST") is None

    def test_list_sessions(self) -> None:
        """List multiple created sessions ordered by creation time."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_01", title="Math", created_at=100.0)
            ledger.create_session("SESSION_02", title="History", created_at=200.0)
            ledger.create_session("SESSION_03", title="Chemistry", created_at=300.0)

            sessions = ledger.list_sessions()
            assert len(sessions) == 3
            assert [s.session_id for s in sessions] == ["SESSION_01", "SESSION_02", "SESSION_03"]

    def test_record_and_get_classifications(self) -> None:
        """Record activity classifications and retrieve complete session history."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_100", title="Seminar")

            r1 = ledger.record_classification(
                session_id="SESSION_100",
                timestamp_seconds=0.0,
                activity_category=ActivityCategory.TEACHER_LED_EXPLANATION,
            )
            r2 = ledger.record_classification(
                session_id="SESSION_100",
                timestamp_seconds=30.0,
                activity_category="QUIET_LECTURE",  # string category conversion
                data_source="SYNTHETIC_SIMULATION",  # string data_source conversion
            )
            r3 = ledger.record_classification(
                session_id="SESSION_100",
                timestamp_seconds=60.0,
                activity_category=ActivityCategory.GROUP_DISCUSSION,
                data_source=DataSource.HARDWARE_SENSOR,
            )

            assert r1.id == 1
            assert r2.id == 2
            assert r3.id == 3

            history = ledger.get_session_classifications("SESSION_100")
            assert len(history) == 3
            assert history[0].activity_category == ActivityCategory.TEACHER_LED_EXPLANATION
            assert history[1].activity_category == ActivityCategory.QUIET_LECTURE
            assert history[2].activity_category == ActivityCategory.GROUP_DISCUSSION
            assert history[0].timestamp_seconds == 0.0
            assert history[1].timestamp_seconds == 30.0
            assert history[2].timestamp_seconds == 60.0

    def test_get_classifications_time_interval_filtering(self) -> None:
        """Querying classifications with start_time and end_time filters results properly."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_FILTER", title="Filtered Session")

            for t in range(0, 100, 10):
                ledger.record_classification(
                    session_id="SESSION_FILTER",
                    timestamp_seconds=float(t),
                    activity_category=ActivityCategory.INDIVIDUAL_WORK,
                )

            # Query [25.0, 65.0] -> should return t=30, 40, 50, 60 (4 records)
            filtered = ledger.get_session_classifications("SESSION_FILTER", start_time=25.0, end_time=65.0)
            assert len(filtered) == 4
            assert [r.timestamp_seconds for r in filtered] == [30.0, 40.0, 50.0, 60.0]

    def test_batch_record_classifications(self) -> None:
        """Batch insertion of classification records works efficiently."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_BATCH", title="Batch Session")

            # Empty batch returns 0
            assert ledger.record_classifications([]) == 0

            # Batch with tuples
            batch_data = [
                ("SESSION_BATCH", 0.0, ActivityCategory.QUIET_LECTURE, DataSource.SYNTHETIC_SIMULATION),
                ("SESSION_BATCH", 10.0, ActivityCategory.INDIVIDUAL_WORK, DataSource.SYNTHETIC_SIMULATION),
            ]
            count = ledger.record_classifications(batch_data)
            assert count == 2

            # Batch with ClassificationRecord instances
            obj_batch = [
                ClassificationRecord(None, "SESSION_BATCH", 20.0, ActivityCategory.TRANSITION, DataSource.SYNTHETIC_SIMULATION)
            ]
            count2 = ledger.record_classifications(obj_batch)
            assert count2 == 1

            history = ledger.get_session_classifications("SESSION_BATCH")
            assert len(history) == 3
            assert history[2].activity_category == ActivityCategory.TRANSITION

    def test_batch_record_invalid_elements(self) -> None:
        """Invalid batch elements raise TypeError or ValueError."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_B")
            with pytest.raises(TypeError):
                ledger.record_classifications(["invalid_item"])
            with pytest.raises(ValueError):
                ledger.record_classifications([("SESSION_B", -1.0, ActivityCategory.QUIET_LECTURE)])

    def test_persistence_after_reopening_database(self, tmp_path: Path) -> None:
        """Ensure records persist on disk after closing and reopening the SQLite database."""
        db_file = tmp_path / "test_drishti_ledger.sqlite3"

        # 1. Open database, insert session and records, then close
        ledger1 = SessionLedger(db_file)
        ledger1.create_session("PERSIST_01", title="Persistent Session", data_source=DataSource.SYNTHETIC_SIMULATION)
        ledger1.record_classification("PERSIST_01", 0.0, ActivityCategory.TEACHER_LED_EXPLANATION)
        ledger1.record_classification("PERSIST_01", 15.0, ActivityCategory.GROUP_DISCUSSION)
        ledger1.close()

        # 2. Reopen same database file with a new SessionLedger instance
        ledger2 = SessionLedger(db_file)
        session = ledger2.get_session("PERSIST_01")
        assert session is not None
        assert session.title == "Persistent Session"

        history = ledger2.get_session_classifications("PERSIST_01")
        assert len(history) == 2
        assert history[0].activity_category == ActivityCategory.TEACHER_LED_EXPLANATION
        assert history[1].activity_category == ActivityCategory.GROUP_DISCUSSION

        # 3. Add another classification to the reopened ledger
        ledger2.record_classification("PERSIST_01", 30.0, ActivityCategory.TRANSITION)
        ledger2.close()

        # 4. Verify third record was appended correctly on next open
        ledger3 = SessionLedger(db_file)
        updated_history = ledger3.get_session_classifications("PERSIST_01")
        assert len(updated_history) == 3
        assert updated_history[2].activity_category == ActivityCategory.TRANSITION
        ledger3.close()

    def test_invalid_session_inputs(self) -> None:
        """Invalid session creation arguments raise appropriate exceptions."""
        with SessionLedger(":memory:") as ledger:
            # Empty / whitespace session ID
            with pytest.raises(ValueError, match="session_id cannot be empty"):
                ledger.create_session("")
            with pytest.raises(ValueError, match="session_id cannot be empty"):
                ledger.create_session("   ")

            # Duplicate session ID
            ledger.create_session("DUP_ID", title="First")
            with pytest.raises(ValueError, match="already exists"):
                ledger.create_session("DUP_ID", title="Duplicate")

            # Invalid data source
            with pytest.raises(ValueError, match="Invalid data_source"):
                ledger.create_session("VALID_ID", data_source="INVALID_SOURCE")
            with pytest.raises(TypeError):
                ledger.create_session("VALID_ID_DS", data_source=123)  # type: ignore

            # Invalid created_at timestamp
            with pytest.raises(ValueError, match="created_at"):
                ledger.create_session("VALID_ID_2", created_at=-5.0)
            with pytest.raises(ValueError, match="created_at"):
                ledger.create_session("VALID_ID_3", created_at=float("nan"))

            # Type errors
            with pytest.raises(TypeError):
                ledger.create_session(123)  # type: ignore
            with pytest.raises(TypeError):
                ledger.create_session("ID", title=999)  # type: ignore
            with pytest.raises(TypeError):
                ledger.get_session(123)  # type: ignore

    def test_invalid_classification_inputs(self) -> None:
        """Invalid classification recording arguments raise appropriate exceptions."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("ACTIVE_SESSION")

            # Non-existent session ID
            with pytest.raises(ValueError, match="does not exist"):
                ledger.record_classification("NON_EXISTENT", 0.0, ActivityCategory.QUIET_LECTURE)

            # Negative timestamp
            with pytest.raises(ValueError, match="timestamp_seconds"):
                ledger.record_classification("ACTIVE_SESSION", -10.0, ActivityCategory.QUIET_LECTURE)

            # Non-finite timestamp
            with pytest.raises(ValueError, match="timestamp_seconds"):
                ledger.record_classification("ACTIVE_SESSION", float("nan"), ActivityCategory.QUIET_LECTURE)

            # Invalid category
            with pytest.raises(ValueError, match="Invalid activity_category"):
                ledger.record_classification("ACTIVE_SESSION", 0.0, "NOT_A_CATEGORY")

            # Invalid data_source
            with pytest.raises(ValueError, match="Invalid data_source"):
                ledger.record_classification("ACTIVE_SESSION", 0.0, ActivityCategory.QUIET_LECTURE, data_source="BAD_DS")
            with pytest.raises(TypeError):
                ledger.record_classification("ACTIVE_SESSION", 0.0, ActivityCategory.QUIET_LECTURE, data_source=999)  # type: ignore

            # Type errors
            with pytest.raises(TypeError):
                ledger.record_classification(123, 0.0, ActivityCategory.QUIET_LECTURE)  # type: ignore
            with pytest.raises(TypeError):
                ledger.record_classification("ACTIVE_SESSION", "not_a_float", ActivityCategory.QUIET_LECTURE)  # type: ignore
            with pytest.raises(TypeError):
                ledger.record_classification("ACTIVE_SESSION", 0.0, 12345)  # type: ignore
            with pytest.raises(TypeError):
                ledger.get_session_classifications(123)  # type: ignore

    def test_cascade_delete_session(self) -> None:
        """Deleting a session cascades to its classifications."""
        with SessionLedger(":memory:") as ledger:
            ledger.create_session("SESSION_TO_DELETE")
            ledger.record_classification("SESSION_TO_DELETE", 0.0, ActivityCategory.QUIET_LECTURE)
            ledger.record_classification("SESSION_TO_DELETE", 10.0, ActivityCategory.INDIVIDUAL_WORK)

            assert len(ledger.get_session_classifications("SESSION_TO_DELETE")) == 2

            # Delete session
            with ledger._conn:
                ledger._conn.execute("DELETE FROM sessions WHERE session_id = 'SESSION_TO_DELETE'")

            assert ledger.get_session("SESSION_TO_DELETE") is None
            assert len(ledger.get_session_classifications("SESSION_TO_DELETE")) == 0
