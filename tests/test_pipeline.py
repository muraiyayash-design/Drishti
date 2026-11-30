"""
DRISHTI — Milestone 2.5 Pipeline Integration Tests.
ZERO SYNTAX — Multimodal Classroom Intelligence.

Tests the full observation chain:
Synchronized Image + Audio -> Extractors -> Rule Engine -> SQLite Ledger
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
import numpy as np
import pytest

from drishti.audio.extractor import AcousticFeatureExtractor
from drishti.core.types import DataSource, PoseFrame, AcousticFrame
from drishti.engine.rules import ActivityCategory
from drishti.pipeline.pipeline import ObservationPipeline, PipelineStepResult
from drishti.storage.ledger import SessionLedger
from drishti.vision.extractor import VisualFeatureExtractor


@pytest.fixture
def temp_db_path(tmp_path):
    return tmp_path / "test_pipeline_run.db"


@pytest.fixture
def sample_video_frame():
    """Returns a valid 120x160 RGB/BGR uint8 frame."""
    return np.zeros((120, 160, 3), dtype=np.uint8)


@pytest.fixture
def sample_audio_chunk():
    """Returns a valid 0.25 second 16 kHz audio buffer."""
    sr = 16000
    duration = 0.25
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 440 Hz tone
    return (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


class TestObservationPipelineInitialization:
    """Verifies construction, validation, and session binding."""

    def test_init_with_path_creates_session(self, temp_db_path):
        with ObservationPipeline("session_alpha", ledger=temp_db_path, title="Hall 101") as pipeline:
            assert pipeline.session_id == "session_alpha"
            assert pipeline.session.title == "Hall 101"
            assert pipeline.session.data_source == DataSource.HARDWARE_SENSOR
            assert pipeline._owns_ledger is True
            assert pipeline._owns_visual is True
            assert pipeline._owns_acoustic is True

    def test_init_with_existing_ledger_instance(self, temp_db_path):
        with SessionLedger(temp_db_path) as ledger:
            ledger.create_session("session_beta", title="Pre-created")
            with ObservationPipeline("session_beta", ledger=ledger) as pipeline:
                assert pipeline.session_id == "session_beta"
                assert pipeline.session.title == "Pre-created"
                assert pipeline._owns_ledger is False

    def test_custom_extractors_injected(self, temp_db_path):
        v_ext = VisualFeatureExtractor()
        a_ext = AcousticFeatureExtractor(default_sample_rate=22050)
        with ObservationPipeline("session_gamma", ledger=temp_db_path, visual_extractor=v_ext, acoustic_extractor=a_ext) as pipeline:
            assert pipeline.visual_extractor is v_ext
            assert pipeline.acoustic_extractor is a_ext
            assert pipeline._owns_visual is False
            assert pipeline._owns_acoustic is False
        v_ext.close()

    def test_invalid_session_id(self, temp_db_path):
        with pytest.raises(TypeError, match="session_id must be str"):
            ObservationPipeline(123, ledger=temp_db_path)

        with pytest.raises(ValueError, match="session_id cannot be empty"):
            ObservationPipeline("", ledger=temp_db_path)

        with pytest.raises(ValueError, match="session_id cannot be empty"):
            ObservationPipeline("   ", ledger=temp_db_path)

    def test_invalid_ledger_type(self):
        with pytest.raises(TypeError, match="ledger must be SessionLedger, str, or Path"):
            ObservationPipeline("session_err", ledger=12345)

    def test_invalid_extractor_types(self, temp_db_path):
        with pytest.raises(TypeError, match="visual_extractor must be VisualFeatureExtractor"):
            ObservationPipeline("sess_err", ledger=temp_db_path, visual_extractor="invalid")

        with pytest.raises(TypeError, match="acoustic_extractor must be AcousticFeatureExtractor"):
            ObservationPipeline("sess_err", ledger=temp_db_path, acoustic_extractor="invalid")


class TestObservationPipelineExecution:
    """Verifies end-to-end processing of synchronized sensor frames."""

    def test_single_step_execution(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        with ObservationPipeline("session_exec_01", ledger=temp_db_path) as pipeline:
            result = pipeline.process_frame(
                image=sample_video_frame,
                audio_chunk=sample_audio_chunk,
                timestamp_seconds=1.5,
                frame_index=15,
                sample_rate=16000,
            )

            assert isinstance(result, PipelineStepResult)
            assert result.session_id == "session_exec_01"
            assert result.timestamp_seconds == 1.5
            assert result.frame_index == 15
            assert isinstance(result.activity_category, ActivityCategory)
            assert isinstance(result.pose_frame, PoseFrame)
            assert isinstance(result.acoustic_frame, AcousticFrame)
            assert result.record.session_id == "session_exec_01"
            assert result.record.activity_category == result.activity_category

    def test_auto_increment_frame_counter(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        with ObservationPipeline("session_auto_idx", ledger=temp_db_path) as pipeline:
            res_0 = pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=0.0)
            res_1 = pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=0.5)
            res_2 = pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=1.0)

            assert res_0.frame_index == 0
            assert res_1.frame_index == 1
            assert res_2.frame_index == 2

            history = pipeline.get_history()
            assert len(history) == 3
            assert [r.timestamp_seconds for r in history] == [0.0, 0.5, 1.0]

    def test_motion_transition_scenario(self, temp_db_path, sample_audio_chunk):
        """Simulates high room motion causing a TRANSITION classification."""
        with ObservationPipeline("session_trans", ledger=temp_db_path) as pipeline:
            # High optical flow motion across the classroom
            pipeline.visual_extractor._compute_motion_density = lambda _: 0.65
            frame = np.zeros((120, 160, 3), dtype=np.uint8)

            result = pipeline.process_frame(frame, sample_audio_chunk, timestamp_seconds=0.1)

            assert result.pose_frame.collective_motion_density >= 0.5
            assert result.activity_category == ActivityCategory.TRANSITION
            assert result.record.activity_category == ActivityCategory.TRANSITION

    def test_quiet_lecture_scenario(self, temp_db_path):
        """Simulates low sound floor and forward-oriented posture."""
        with ObservationPipeline("session_quiet", ledger=temp_db_path) as pipeline:
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            # Pure silence audio
            silence = np.zeros(4000, dtype=np.float32)

            res = pipeline.process_frame(frame, silence, timestamp_seconds=0.0)
            # Silent room with 0 motion defaults to QUIET_LECTURE (pitch=0, yaw=0, silent sound floor)
            assert res.activity_category == ActivityCategory.QUIET_LECTURE

    def test_pipeline_reset(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        with ObservationPipeline("session_reset", ledger=temp_db_path) as pipeline:
            pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=0.0)
            assert pipeline._frame_counter == 1
            assert pipeline.visual_extractor._prev_gray is not None

            pipeline.reset()
            assert pipeline._frame_counter == 0
            assert pipeline.visual_extractor._prev_gray is None


class TestInputValidationAndErrorHandling:
    """Verifies strict input rejection for malformed frames, chunks, or timestamps."""

    def test_invalid_image_type(self, temp_db_path, sample_audio_chunk):
        with ObservationPipeline("session_val", ledger=temp_db_path) as pipeline:
            with pytest.raises(TypeError, match="image must be np.ndarray"):
                pipeline.process_frame("not_an_image", sample_audio_chunk, timestamp_seconds=0.0)

    def test_invalid_audio_type(self, temp_db_path, sample_video_frame):
        with ObservationPipeline("session_val", ledger=temp_db_path) as pipeline:
            with pytest.raises(TypeError, match="audio_chunk must be np.ndarray"):
                pipeline.process_frame(sample_video_frame, [0.1, 0.2], timestamp_seconds=0.0)

    def test_invalid_timestamp_types_and_ranges(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        with ObservationPipeline("session_val", ledger=temp_db_path) as pipeline:
            with pytest.raises(TypeError, match="timestamp_seconds must be a number"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds="0.0")

            with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=-1.0)

            with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=float('nan'))

            with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=float('inf'))

    def test_invalid_frame_index(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        with ObservationPipeline("session_val", ledger=temp_db_path) as pipeline:
            with pytest.raises(ValueError, match="frame_index must be non-negative integer"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=0.0, frame_index=-1)

            with pytest.raises(ValueError, match="frame_index must be non-negative integer"):
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=0.0, frame_index=2.5)


class TestReopeningDatabasePersistence:
    """Verifies that classifications stored by the pipeline persist and can be retrieved after reopening."""

    def test_persistence_across_sessions_and_reopen(self, temp_db_path, sample_video_frame, sample_audio_chunk):
        # Step 1: Run pipeline and store classifications
        with ObservationPipeline("session_persist_test", ledger=temp_db_path, title="Persistence Run") as pipeline:
            for t in [0.0, 1.0, 2.0, 3.0]:
                pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=t)

        # Database is completely closed here.

        # Step 2: Reopen SQLite database directly via a new SessionLedger instance
        with SessionLedger(temp_db_path) as reopened_ledger:
            session = reopened_ledger.get_session("session_persist_test")
            assert session is not None
            assert session.session_id == "session_persist_test"
            assert session.title == "Persistence Run"
            assert session.data_source == DataSource.HARDWARE_SENSOR

            records = reopened_ledger.get_session_classifications("session_persist_test")
            assert len(records) == 4
            assert [r.timestamp_seconds for r in records] == [0.0, 1.0, 2.0, 3.0]
            for r in records:
                assert isinstance(r.activity_category, ActivityCategory)
                assert r.data_source == DataSource.HARDWARE_SENSOR

            # Verify time filtering
            sliced = reopened_ledger.get_session_classifications("session_persist_test", start_time=0.5, end_time=2.5)
            assert len(sliced) == 2
            assert [r.timestamp_seconds for r in sliced] == [1.0, 2.0]

        # Step 3: Attach a second pipeline instance to the same database file and append more frames
        with ObservationPipeline("session_persist_test", ledger=temp_db_path) as second_pipeline:
            # Continue session
            second_pipeline.process_frame(sample_video_frame, sample_audio_chunk, timestamp_seconds=4.0)
            history = second_pipeline.get_history()
            assert len(history) == 5
            assert history[-1].timestamp_seconds == 4.0
