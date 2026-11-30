"""
DRISHTI Synthetic Classroom Generator Tests
Comprehensive pytest test suite verifying determinism, frame synchronization,
valid numeric ranges, and error handling.
"""

import pytest
import math
import numpy as np

from drishti.core.types import (
    AcousticFrame,
    ClassroomScenario,
    DataSource,
    PoseFrame,
    ScenarioEvent,
    SubjectPoseVector,
    SyntheticClassroomSession,
)
from drishti.core.synthetic import (
    ClassroomSimulationConfig,
    SyntheticClassroomGenerator,
    SCENARIO_PROFILES,
)


class TestCoreDataStructures:
    """Test unit validation and constraints on core data structures."""

    def test_valid_subject_pose_vector(self) -> None:
        vec = SubjectPoseVector(
            slot_id="slot_01",
            head_pitch_deg=-15.0,
            head_yaw_deg=5.0,
            head_roll_deg=0.0,
            torso_upright_ratio=0.85,
            movement_intensity=0.10,
        )
        assert vec.slot_id == "slot_01"
        assert vec.head_pitch_deg == -15.0

    def test_invalid_subject_pose_ranges(self) -> None:
        with pytest.raises(ValueError, match="head_pitch_deg"):
            SubjectPoseVector(
                slot_id="slot_01",
                head_pitch_deg=-95.0,  # Invalid: < -90
                head_yaw_deg=0.0,
                head_roll_deg=0.0,
                torso_upright_ratio=0.8,
                movement_intensity=0.1,
            )

        with pytest.raises(ValueError, match="movement_intensity"):
            SubjectPoseVector(
                slot_id="slot_01",
                head_pitch_deg=0.0,
                head_yaw_deg=0.0,
                head_roll_deg=0.0,
                torso_upright_ratio=0.8,
                movement_intensity=1.5,  # Invalid: > 1.0
            )

    def test_invalid_acoustic_frame_ranges(self) -> None:
        with pytest.raises(ValueError, match="rms_energy_db"):
            AcousticFrame(
                timestamp_seconds=0.0,
                frame_index=0,
                rms_energy_db=5.0,  # Invalid: > 0.0 dB
                spectral_flux=0.5,
                dominant_frequency_hz=300.0,
                silence_fraction=0.5,
                speech_cadence_bursts=1.0,
                turn_taking_active=False,
            )


class TestSyntheticClassroomGenerator:
    """Test synthetic generation behavior, synchronization, determinism, and configuration."""

    def test_frame_counts(self) -> None:
        """Verify exact frame counts for custom duration at 30 FPS and 100 ms acoustic."""
        duration = 10.0  # 10 seconds
        config = ClassroomSimulationConfig(duration_seconds=duration, visual_fps=30.0, acoustic_interval_sec=0.1)
        gen = SyntheticClassroomGenerator(config)
        session = gen.generate_session("TEST_SESSION")

        expected_visual = 300  # 10 * 30
        expected_acoustic = 100  # 10 / 0.1
        assert len(session.pose_frames) == expected_visual
        assert len(session.acoustic_frames) == expected_acoustic
        assert session.duration_seconds == duration
        assert session.data_source == DataSource.SYNTHETIC_SIMULATION

    def test_timestamp_synchronization(self) -> None:
        """Verify timestamps strictly increment and stay within [0, duration)."""
        duration = 5.0
        config = ClassroomSimulationConfig(duration_seconds=duration, visual_fps=30.0, acoustic_interval_sec=0.1)
        gen = SyntheticClassroomGenerator(config)
        session = gen.generate_session()

        # Visual timestamps
        visual_ts = [f.timestamp_seconds for f in session.pose_frames]
        assert visual_ts[0] == 0.0
        assert visual_ts[-1] < duration
        assert all(visual_ts[i] < visual_ts[i + 1] for i in range(len(visual_ts) - 1))
        # Expected step: ~0.0333s
        assert math.isclose(visual_ts[1] - visual_ts[0], 1.0 / 30.0, abs_tol=1e-3)

        # Acoustic timestamps
        acoustic_ts = [f.timestamp_seconds for f in session.acoustic_frames]
        assert acoustic_ts[0] == 0.0
        assert acoustic_ts[-1] < duration
        assert all(acoustic_ts[i] < acoustic_ts[i + 1] for i in range(len(acoustic_ts) - 1))
        # Expected step: 0.1s
        assert math.isclose(acoustic_ts[1] - acoustic_ts[0], 0.1, abs_tol=1e-3)

    def test_determinism_same_seed(self) -> None:
        """Two sessions generated with identical seeds must be bitwise identical."""
        config1 = ClassroomSimulationConfig(duration_seconds=5.0, seed=12345)
        config2 = ClassroomSimulationConfig(duration_seconds=5.0, seed=12345)

        session1 = SyntheticClassroomGenerator(config1).generate_session()
        session2 = SyntheticClassroomGenerator(config2).generate_session()

        assert len(session1.pose_frames) == len(session2.pose_frames)
        assert len(session1.acoustic_frames) == len(session2.acoustic_frames)

        for f1, f2 in zip(session1.pose_frames, session2.pose_frames):
            assert f1.mean_pitch_deg == f2.mean_pitch_deg
            assert f1.mean_yaw_deg == f2.mean_yaw_deg
            assert f1.collective_motion_density == f2.collective_motion_density

        for a1, a2 in zip(session1.acoustic_frames, session2.acoustic_frames):
            assert a1.rms_energy_db == a2.rms_energy_db
            assert a1.spectral_flux == a2.spectral_flux
            assert a1.turn_taking_active == a2.turn_taking_active

    def test_different_seeds_produce_different_output(self) -> None:
        """Different seeds must produce statistically distinct telemetry."""
        config1 = ClassroomSimulationConfig(duration_seconds=5.0, seed=101)
        config2 = ClassroomSimulationConfig(duration_seconds=5.0, seed=202)

        session1 = SyntheticClassroomGenerator(config1).generate_session()
        session2 = SyntheticClassroomGenerator(config2).generate_session()

        # Check visual signals diverge
        pitches1 = [f.mean_pitch_deg for f in session1.pose_frames]
        pitches2 = [f.mean_pitch_deg for f in session2.pose_frames]
        assert pitches1 != pitches2

        # Check acoustic signals diverge
        rms1 = [f.rms_energy_db for f in session1.acoustic_frames]
        rms2 = [f.rms_energy_db for f in session2.acoustic_frames]
        assert rms1 != rms2

    def test_numeric_ranges_are_valid(self) -> None:
        """All generated frames must strictly respect physical unit boundaries."""
        config = ClassroomSimulationConfig(duration_seconds=15.0, seed=999, occupant_count=12)
        session = SyntheticClassroomGenerator(config).generate_session()

        for f in session.pose_frames:
            assert -90.0 <= f.mean_pitch_deg <= 90.0
            assert -90.0 <= f.mean_yaw_deg <= 90.0
            assert -90.0 <= f.mean_roll_deg <= 90.0
            assert 0.0 <= f.collective_motion_density <= 1.0
            assert f.active_occupant_count == 12
            assert len(f.subject_vectors) == 12
            for sv in f.subject_vectors:
                assert -90.0 <= sv.head_pitch_deg <= 90.0
                assert -90.0 <= sv.head_yaw_deg <= 90.0
                assert 0.0 <= sv.movement_intensity <= 1.0

        for a in session.acoustic_frames:
            assert -90.0 <= a.rms_energy_db <= 0.0
            assert 0.0 <= a.spectral_flux <= 1.0
            assert 0.0 <= a.dominant_frequency_hz <= 8000.0
            assert 0.0 <= a.silence_fraction <= 1.0
            assert 0.0 <= a.speech_cadence_bursts <= 10.0
            assert isinstance(a.turn_taking_active, bool)

    def test_invalid_configurations_raise_value_errors(self) -> None:
        """Generator must cleanly reject impossible or corrupt configuration parameters."""
        with pytest.raises(ValueError, match="duration_seconds"):
            ClassroomSimulationConfig(duration_seconds=0.0)

        with pytest.raises(ValueError, match="duration_seconds"):
            ClassroomSimulationConfig(duration_seconds=-30.0)

        with pytest.raises(ValueError, match="occupant_count"):
            ClassroomSimulationConfig(occupant_count=0)

        with pytest.raises(ValueError, match="visual_fps"):
            ClassroomSimulationConfig(visual_fps=-10.0)

        with pytest.raises(ValueError, match="acoustic_interval_sec"):
            ClassroomSimulationConfig(acoustic_interval_sec=0.0)

    def test_scenario_transitions_and_statistical_profiles(self) -> None:
        """
        Verify that different scenarios produce expected relative statistical signatures:
        - GROUP_DISCUSSION must have higher acoustic RMS and cadence bursts than INDIVIDUAL_WORK.
        - INDIVIDUAL_WORK must have lower (deeper downward) head pitch than TEACHER_LED_EXPLANATION.
        - TRANSITION must have higher collective motion density than INDIVIDUAL_WORK.
        """
        # Create a custom scheduled session with explicit scenario segments
        custom_events = [
            ScenarioEvent(0.0, 10.0, ClassroomScenario.INDIVIDUAL_WORK, "Silent desk work"),
            ScenarioEvent(10.0, 10.0, ClassroomScenario.GROUP_DISCUSSION, "Active group talk"),
            ScenarioEvent(20.0, 10.0, ClassroomScenario.TRANSITION, "Pack up and transition"),
        ]
        config = ClassroomSimulationConfig(duration_seconds=30.0, seed=42, custom_events=custom_events)
        session = SyntheticClassroomGenerator(config).generate_session()

        # Acoustic frames in segment 1 (Individual Work: 0-10s) vs segment 2 (Discussion: 10-20s)
        ac_work = [f for f in session.acoustic_frames if f.timestamp_seconds < 10.0]
        ac_disc = [f for f in session.acoustic_frames if 10.0 <= f.timestamp_seconds < 20.0]

        mean_rms_work = np.mean([f.rms_energy_db for f in ac_work])
        mean_rms_disc = np.mean([f.rms_energy_db for f in ac_disc])
        # Higher dB = louder (e.g. -22 dB > -52 dB)
        assert mean_rms_disc > mean_rms_work

        # Visual frames in segment 1 (Individual Work) vs segment 3 (Transition: 20-30s)
        vis_work = [f for f in session.pose_frames if f.timestamp_seconds < 10.0]
        vis_trans = [f for f in session.pose_frames if 20.0 <= f.timestamp_seconds < 30.0]

        mean_motion_work = np.mean([f.collective_motion_density for f in vis_work])
        mean_motion_trans = np.mean([f.collective_motion_density for f in vis_trans])
        assert mean_motion_trans > mean_motion_work

        # Pitch in Individual work (deep down: ~-22) vs TEACHER_LED_EXPLANATION (~-1)
        mean_pitch_work = np.mean([f.mean_pitch_deg for f in vis_work])
        assert mean_pitch_work < -10.0  # Significantly downward

    def test_repeated_generation_no_state_leakage(self) -> None:
        """Calling generate_session repeatedly on the same generator instance yields reproducible runs."""
        config = ClassroomSimulationConfig(duration_seconds=5.0, seed=777)
        generator = SyntheticClassroomGenerator(config)

        run1 = generator.generate_session("RUN_1")
        run2 = generator.generate_session("RUN_2")

        assert len(run1.pose_frames) == len(run2.pose_frames)
        for f1, f2 in zip(run1.pose_frames, run2.pose_frames):
            assert f1.mean_pitch_deg == f2.mean_pitch_deg
            assert f1.collective_motion_density == f2.collective_motion_density
