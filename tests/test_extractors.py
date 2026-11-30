"""
DRISHTI — Milestone 2.4 Sensor Feature Extraction Unit & Integration Tests.
ZERO SYNTAX — Multimodal Classroom Intelligence.

Tests:
1. VisualFeatureExtractor:
   - OpenCV Optical Flow motion computation.
   - MediaPipe PoseLandmarker inference (when model present or gracefully bypassed).
   - Frame formatting (BGR, RGB, Grayscale, single-channel).
   - Validation & type safety (non-ndarray, non-uint8, dimension errors, resolution limits, timestamps).
   - Context manager & state reset.
2. AcousticFeatureExtractor:
   - Librosa RMS dB calculation.
   - Silence fraction across sub-windows.
   - Spectral centroid / dominant frequency.
   - Speech cadence bursts & turn-taking detection.
   - Validation & type safety (non-ndarray, empty, 3D, sample rates, timestamps).
3. End-to-End Pipeline Integration:
   - Extractor -> Rule Engine (evaluate_classroom_activity) -> SessionLedger persistence.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
import numpy as np
import pytest

from drishti.audio.extractor import AcousticFeatureExtractor
from drishti.core.types import AcousticFrame, DataSource, PoseFrame
from drishti.engine.rules import ActivityCategory, evaluate_classroom_activity
from drishti.storage.ledger import SessionLedger
from drishti.vision.extractor import DEFAULT_MODEL_PATH, VisualFeatureExtractor


class TestVisualFeatureExtractor:
    """Tests for VisualFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        ext = VisualFeatureExtractor()
        yield ext
        ext.close()

    def test_default_initialization(self, extractor):
        assert extractor.max_occupants == 24
        assert extractor.model_path == DEFAULT_MODEL_PATH
        if DEFAULT_MODEL_PATH.is_file():
            assert extractor._landmarker is not None

    def test_context_manager(self):
        with VisualFeatureExtractor() as ext:
            assert ext.max_occupants == 24
        assert ext._landmarker is None
        assert ext._prev_gray is None

    def test_missing_model_fallback(self):
        """Extractor should initialize safely even if model file is not present."""
        with VisualFeatureExtractor(model_path=Path("non_existent_model.task")) as ext:
            assert ext._landmarker is None
            # Optical flow should still work
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            pose = ext.extract_pose_frame(img, timestamp_seconds=1.0, frame_index=1)
            assert isinstance(pose, PoseFrame)
            assert pose.collective_motion_density == 0.0
            assert pose.active_occupant_count == 0
            assert pose.data_source == DataSource.HARDWARE_SENSOR

    def test_optical_flow_static_vs_motion(self, extractor):
        """Consecutive identical frames should have zero motion; modified frames should have > 0."""
        frame_a = np.zeros((120, 160, 3), dtype=np.uint8)
        frame_b = np.zeros((120, 160, 3), dtype=np.uint8)

        # First frame initializes reference
        pose_1 = extractor.extract_pose_frame(frame_a, timestamp_seconds=0.0, frame_index=0)
        assert pose_1.collective_motion_density == 0.0

        # Second identical frame -> 0 motion
        pose_2 = extractor.extract_pose_frame(frame_b, timestamp_seconds=0.1, frame_index=1)
        assert pose_2.collective_motion_density == 0.0

        # Third frame with large shifted block -> motion > 0
        frame_c = frame_b.copy()
        frame_c[30:90, 40:120] = 255
        pose_3 = extractor.extract_pose_frame(frame_c, timestamp_seconds=0.2, frame_index=2)
        assert pose_3.collective_motion_density > 0.0
        assert pose_3.collective_motion_density <= 1.0

    def test_image_channel_formats(self, extractor):
        """Supports 3-channel BGR, 2D Grayscale, and 3D HxWx1 grayscale."""
        # 2D Grayscale
        gray = np.full((64, 64), 128, dtype=np.uint8)
        pose_gray = extractor.extract_pose_frame(gray, timestamp_seconds=0.5, frame_index=5)
        assert isinstance(pose_gray, PoseFrame)
        assert pose_gray.frame_index == 5

        # 3D HxWx1
        h_w_1 = np.full((64, 64, 1), 128, dtype=np.uint8)
        pose_hw1 = extractor.extract_pose_frame(h_w_1, timestamp_seconds=0.6, frame_index=6)
        assert isinstance(pose_hw1, PoseFrame)

        # Standard 3-channel
        bgr = np.full((64, 64, 3), 128, dtype=np.uint8)
        pose_bgr = extractor.extract_pose_frame(bgr, timestamp_seconds=0.7, frame_index=7)
        assert isinstance(pose_bgr, PoseFrame)

    def test_reset_clears_previous_frame(self, extractor):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        extractor.extract_pose_frame(frame, timestamp_seconds=0.0)
        assert extractor._prev_gray is not None

        extractor.reset()
        assert extractor._prev_gray is None

    def test_landmark_pose_metric_computation(self, extractor):
        """Tests landmark parsing math (pitch, yaw, roll, upright) using mock landmarks."""
        from unittest.mock import MagicMock

        class MockLandmark:
            def __init__(self, x=0.5, y=0.5, z=0.0):
                self.x = x
                self.y = y
                self.z = z

        # Construct 33 landmarks
        landmarks = [MockLandmark() for _ in range(33)]
        # Nose: 0
        landmarks[0] = MockLandmark(x=0.50, y=0.20, z=0.0)
        # Left ear: 7, Right ear: 8
        landmarks[7] = MockLandmark(x=0.45, y=0.20, z=0.0)
        landmarks[8] = MockLandmark(x=0.55, y=0.20, z=0.0)
        # Shoulders: 11 (left), 12 (right)
        landmarks[11] = MockLandmark(x=0.40, y=0.35, z=0.0)
        landmarks[12] = MockLandmark(x=0.60, y=0.35, z=0.0)
        # Hips: 23 (left), 24 (right)
        landmarks[23] = MockLandmark(x=0.42, y=0.70, z=0.0)
        landmarks[24] = MockLandmark(x=0.58, y=0.70, z=0.0)

        mock_result = MagicMock()
        mock_result.pose_landmarks = [landmarks]

        extractor._landmarker = MagicMock()
        extractor._landmarker.detect.return_value = mock_result

        img = np.zeros((100, 100, 3), dtype=np.uint8)
        pose = extractor.extract_pose_frame(img, timestamp_seconds=1.0, frame_index=10)

        assert pose.active_occupant_count == 1
        assert len(pose.subject_vectors) == 1
        subj = pose.subject_vectors[0]
        assert subj.slot_id == "slot_01"
        assert -90.0 <= subj.head_pitch_deg <= 90.0
        assert -90.0 <= subj.head_yaw_deg <= 90.0
        assert -90.0 <= subj.head_roll_deg <= 90.0
        assert 0.0 <= subj.torso_upright_ratio <= 1.0
        assert subj.torso_upright_ratio > 0.8  # vertical spine in mock

    def test_invalid_image_type(self, extractor):
        with pytest.raises(TypeError, match="image must be np.ndarray"):
            extractor.extract_pose_frame("not_an_array", timestamp_seconds=0.0)

    def test_invalid_image_dtype(self, extractor):
        float_img = np.zeros((64, 64, 3), dtype=np.float32)
        with pytest.raises(TypeError, match="image dtype must be uint8"):
            extractor.extract_pose_frame(float_img, timestamp_seconds=0.0)

    def test_invalid_image_dimensions(self, extractor):
        img_1d = np.zeros(100, dtype=np.uint8)
        with pytest.raises(ValueError, match="image must have 2 or 3 dimensions"):
            extractor.extract_pose_frame(img_1d, timestamp_seconds=0.0)

        img_4d = np.zeros((2, 64, 64, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="image must have 2 or 3 dimensions"):
            extractor.extract_pose_frame(img_4d, timestamp_seconds=0.0)

    def test_image_resolution_too_small(self, extractor):
        small_img = np.zeros((8, 8, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="image resolution too small"):
            extractor.extract_pose_frame(small_img, timestamp_seconds=0.0)

    def test_invalid_timestamps(self, extractor):
        img = np.zeros((64, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
            extractor.extract_pose_frame(img, timestamp_seconds=-1.0)

        with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
            extractor.extract_pose_frame(img, timestamp_seconds=float('nan'))

        with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
            extractor.extract_pose_frame(img, timestamp_seconds=float('inf'))

        with pytest.raises(TypeError, match="timestamp_seconds must be a number"):
            extractor.extract_pose_frame(img, timestamp_seconds="0.0")

    def test_invalid_frame_index(self, extractor):
        img = np.zeros((64, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="frame_index must be non-negative"):
            extractor.extract_pose_frame(img, timestamp_seconds=0.0, frame_index=-5)

        with pytest.raises(ValueError, match="frame_index must be non-negative"):
            extractor.extract_pose_frame(img, timestamp_seconds=0.0, frame_index=1.5)  # non-int


class TestAcousticFeatureExtractor:
    """Tests for AcousticFeatureExtractor."""

    @pytest.fixture
    def extractor(self):
        return AcousticFeatureExtractor(default_sample_rate=16000)

    def test_silence_chunk(self, extractor):
        """Pure silence should yield low RMS dB (-90.0) and high silence fraction (1.0)."""
        sr = 16000
        duration_sec = 0.5
        silence = np.zeros(int(sr * duration_sec), dtype=np.float32)

        acoustic = extractor.extract_acoustic_frame(silence, sample_rate=sr, timestamp_seconds=0.0)
        assert isinstance(acoustic, AcousticFrame)
        assert acoustic.rms_energy_db <= -80.0
        assert acoustic.silence_fraction >= 0.95
        assert acoustic.speech_cadence_bursts == 0.0
        assert acoustic.turn_taking_active is False
        assert acoustic.data_source == DataSource.HARDWARE_SENSOR

    def test_sine_wave_tone(self, extractor):
        """A 1000 Hz pure sine wave tone at moderate amplitude."""
        sr = 16000
        duration_sec = 0.5
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        sine = 0.5 * np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)

        acoustic = extractor.extract_acoustic_frame(sine, sample_rate=sr, timestamp_seconds=1.5, frame_index=3)
        assert acoustic.timestamp_seconds == 1.5
        assert acoustic.frame_index == 3
        assert acoustic.rms_energy_db > -30.0
        # Centroid near 1000 Hz
        assert 800.0 <= acoustic.dominant_frequency_hz <= 1400.0
        assert acoustic.silence_fraction < 0.2

    def test_stereo_chunk_handled(self, extractor):
        """2D stereo audio array should be averaged down to mono float32."""
        sr = 16000
        samples = int(sr * 0.25)
        stereo = np.zeros((samples, 2), dtype=np.float32)
        stereo[:, 0] = 0.2
        stereo[:, 1] = 0.4

        acoustic = extractor.extract_acoustic_frame(stereo, sample_rate=sr, timestamp_seconds=2.0)
        assert isinstance(acoustic, AcousticFrame)
        assert acoustic.rms_energy_db > -40.0

    def test_int16_pcm_normalization(self, extractor):
        """Raw int16 audio data (> 1.5 amplitude) normalized without clipping."""
        sr = 16000
        samples = int(sr * 0.2)
        int16_data = np.full(samples, 16384, dtype=np.int16)

        acoustic = extractor.extract_acoustic_frame(int16_data, sample_rate=sr, timestamp_seconds=3.0)
        assert isinstance(acoustic, AcousticFrame)
        # 16384 / 32768 = 0.5 amplitude -> 20 * log10(0.5) ≈ -6.02 dB
        assert -8.0 <= acoustic.rms_energy_db <= -4.0

    def test_cadence_and_turn_taking(self, extractor):
        """Simulated modulated speech bursts should yield cadence bursts > 0."""
        sr = 16000
        duration_sec = 1.0
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        # Create pulses at 4 Hz
        pulse_env = (np.sin(2 * np.pi * 4.0 * t) > 0.5).astype(np.float32)
        carrier = np.sin(2 * np.pi * 800.0 * t).astype(np.float32)
        audio = pulse_env * carrier * 0.8

        acoustic = extractor.extract_acoustic_frame(audio, sample_rate=sr, timestamp_seconds=0.0)
        assert acoustic.speech_cadence_bursts > 0.0
        assert 0.0 <= acoustic.speech_cadence_bursts <= 10.0

    def test_short_chunk_fallback(self, extractor):
        """A tiny chunk shorter than STFT windows still outputs valid frame without crashing."""
        tiny = np.array([0.1, -0.1, 0.05], dtype=np.float32)
        acoustic = extractor.extract_acoustic_frame(tiny, timestamp_seconds=0.1)
        assert isinstance(acoustic, AcousticFrame)
        assert acoustic.dominant_frequency_hz == 0.0
        assert acoustic.speech_cadence_bursts == 0.0

    def test_invalid_audio_type(self, extractor):
        with pytest.raises(TypeError, match="audio_chunk must be np.ndarray"):
            extractor.extract_acoustic_frame([0.1, 0.2, 0.3])

    def test_empty_audio_chunk(self, extractor):
        with pytest.raises(ValueError, match="audio_chunk cannot be empty"):
            extractor.extract_acoustic_frame(np.array([], dtype=np.float32))

    def test_invalid_dimensions(self, extractor):
        chunk_3d = np.zeros((2, 100, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="unsupported ndim=3"):
            extractor.extract_acoustic_frame(chunk_3d)

    def test_invalid_sample_rate(self, extractor):
        chunk = np.zeros(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="sample_rate must be positive integer"):
            extractor.extract_acoustic_frame(chunk, sample_rate=0)
        with pytest.raises(ValueError, match="sample_rate must be positive integer"):
            extractor.extract_acoustic_frame(chunk, sample_rate=-16000)
        with pytest.raises(ValueError, match="sample_rate must be positive integer"):
            extractor.extract_acoustic_frame(chunk, sample_rate=200000)
        with pytest.raises(ValueError, match="sample_rate must be positive integer"):
            extractor.extract_acoustic_frame(chunk, sample_rate=16000.5)

    def test_invalid_timestamp(self, extractor):
        chunk = np.zeros(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
            extractor.extract_acoustic_frame(chunk, timestamp_seconds=-0.5)
        with pytest.raises(ValueError, match="timestamp_seconds must be non-negative"):
            extractor.extract_acoustic_frame(chunk, timestamp_seconds=float('nan'))
        with pytest.raises(TypeError, match="timestamp_seconds must be a number"):
            extractor.extract_acoustic_frame(chunk, timestamp_seconds=None)

    def test_invalid_frame_index(self, extractor):
        chunk = np.zeros(1000, dtype=np.float32)
        with pytest.raises(ValueError, match="frame_index must be non-negative"):
            extractor.extract_acoustic_frame(chunk, frame_index=-1)
        with pytest.raises(ValueError, match="frame_index must be non-negative"):
            extractor.extract_acoustic_frame(chunk, frame_index="0")


class TestEndToEndFeatureExtractionPipeline:
    """Verifies complete end-to-end flow: Extractors -> Rule Engine -> Ledger Persistence."""

    def test_end_to_end_extraction_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test_pipeline.db"
            with SessionLedger(db_path) as ledger:
                session = ledger.create_session(
                    session_id="sensor_session_01",
                    title="Hardware Observation Run",
                    data_source=DataSource.HARDWARE_SENSOR,
                )
                assert session.session_id == "sensor_session_01"

                # Create sample image & audio chunk
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                sr = 16000
                duration_sec = 0.5
                t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
                audio = 0.3 * np.sin(2 * np.pi * 350.0 * t).astype(np.float32)

                with VisualFeatureExtractor() as v_ext:
                    pose_frame = v_ext.extract_pose_frame(img, timestamp_seconds=0.0, frame_index=0)

                a_ext = AcousticFeatureExtractor(default_sample_rate=sr)
                acoustic_frame = a_ext.extract_acoustic_frame(audio, sample_rate=sr, timestamp_seconds=0.0, frame_index=0)

                # Validate extracted frames
                assert pose_frame.data_source == DataSource.HARDWARE_SENSOR
                assert acoustic_frame.data_source == DataSource.HARDWARE_SENSOR

                # Pass into rule engine
                category = evaluate_classroom_activity(pose_frame, acoustic_frame)
                assert isinstance(category, ActivityCategory)

                # Record in ledger
                record = ledger.record_classification(
                    session_id="sensor_session_01",
                    timestamp_seconds=0.0,
                    activity_category=category,
                    data_source=DataSource.HARDWARE_SENSOR,
                )
                assert record.activity_category == category
                assert record.session_id == "sensor_session_01"

                # Retrieve and verify
                records = ledger.get_session_classifications("sensor_session_01")
                assert len(records) == 1
                assert records[0].activity_category == category
                assert records[0].data_source == DataSource.HARDWARE_SENSOR
